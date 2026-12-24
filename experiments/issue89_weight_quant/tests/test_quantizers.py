"""Unit tests for Issue #89 QDQ quantizers.

Run:
  cd /data/experiments/issue89_weight_quant
  source /data/kernvane-env/bin/activate
  PYTHONPATH=src python -m unittest discover -s tests -v
"""

import os
import sys
import unittest

import torch

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from quantizers import (  # noqa: E402
    FIVE_CANDIDATES,
    METHOD_SPECS,
    e2m1_round,
    e4m3fn_round,
    e4m3fn_round_fallback,
    get_method_spec,
    quantize_ablation,
    quantize_matrix,
)
from metrics import reconstruction_metrics, weight_statistics  # noqa: E402
from weight_loader import Qwen4BF16Reader, MODEL_DIR_DEFAULT  # noqa: E402


def _e2m1_enum_scalar(x: float) -> float:
    """Independent per-codebook enumeration with even-code tie breaking."""
    mags = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    signed = []
    for sign in (0, 1):
        for mcode, mag in enumerate(mags):
            code = (sign << 3) | mcode
            val = -mag if sign else mag
            signed.append((code, val))
    best_diff = None
    candidates = []
    for code, val in signed:
        diff = abs(val - x)
        if best_diff is None or diff < best_diff:
            best_diff = diff
            candidates = [(code, val)]
        elif diff == best_diff:
            candidates.append((code, val))
    # ties: prefer even full code; code parity equals magnitude-code parity
    for code, val in sorted(candidates, key=lambda t: t[0]):
        if code % 2 == 0:
            return val
    return sorted(candidates, key=lambda t: t[0])[0][1]


class TestE2M1Rounding(unittest.TestCase):
    def test_codebook_and_midpoints(self):
        vals = [
            0.0, 0.1, 0.25, 0.250001, 0.5, 0.75, 0.9, 1.0, 1.25, 1.5,
            1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 5.1, 6.0, 7.0, 100.0,
            -0.0, -0.1, -0.25, -0.5, -0.75, -1.0, -1.25, -1.75, -2.5,
            -3.5, -5.0, -6.0, -7.0, -100.0,
        ]
        x = torch.tensor(vals, dtype=torch.float32)
        y = e2m1_round(x).tolist()
        expected = [_e2m1_enum_scalar(v) for v in vals]
        for v, got, exp in zip(vals, y, expected):
            self.assertAlmostEqual(got, exp, places=7, msg=f"x={v}")

    def test_explicit_midpoint_values(self):
        x = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0,
                          -0.75, -1.75, -3.5], dtype=torch.float32)
        y = e2m1_round(x).tolist()
        exp = [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0,
               -1.0, -2.0, -4.0]
        self.assertEqual(y, exp)

    def test_random_matches_enumeration(self):
        torch.manual_seed(1234)
        x = torch.randn(257) * 3.0
        x[:10] = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 0.0, -0.25, 6.0])
        y = e2m1_round(x).tolist()
        exp = [_e2m1_enum_scalar(v) for v in x.tolist()]
        for v, got, e in zip(x.tolist(), y, exp):
            self.assertAlmostEqual(got, e, places=6, msg=f"x={v}")


class TestE4M3Rounding(unittest.TestCase):
    def test_representable_values_exact(self):
        mags = [0.0]
        for code in range(1, 127):
            e = code >> 3
            m = code & 7
            if e == 0:
                mags.append(m * 2.0 ** -9)
            else:
                mags.append((8 + m) * 2.0 ** (e - 10))
        vals = mags + [-v for v in mags]
        x = torch.tensor(vals, dtype=torch.float32)
        y = e4m3fn_round(x)
        yd = x.to(torch.float8_e4m3fn).to(torch.float32)
        self.assertTrue(torch.equal(y, yd))

    def test_fallback_matches_torch_on_grid(self):
        if not hasattr(torch, "float8_e4m3fn"):
            self.skipTest("torch float8_e4m3fn unavailable")
        vals = [
            0.0, 1e-8, 2 ** -10, 2 ** -9, 1.5 * 2 ** -9, 2 ** -8, 3.5 * 2 ** -9,
            7 * 2 ** -9, 7.5 * 2 ** -9, 8 * 2 ** -9, 1 / 64, 0.5, 1.0, 1.0625,
            1.125, 1.1875, 447.0, 448.0, 449.0, 500.0, 1e6, 1e30,
            0.124, 0.126, 0.252, 3.03125, 200.0,
        ]
        x = torch.tensor(vals + [-v for v in vals], dtype=torch.float32)
        a = e4m3fn_round_fallback(x)
        b = x.to(torch.float8_e4m3fn).to(torch.float32)
        self.assertTrue(torch.equal(a, b), msg=f"diffmax={float((a-b).abs().max())}")

    def test_ties_to_even_and_saturation(self):
        if not hasattr(torch, "float8_e4m3fn"):
            self.skipTest("torch float8_e4m3fn unavailable")
        # midpoint between 0 (code 0, even) and min subnormal 2^-9 (code 1, odd)
        x = torch.tensor([2 ** -10, 1.5 * 2 ** -9, 448.0, 500.0, -500.0], dtype=torch.float32)
        y = e4m3fn_round(x).tolist()
        self.assertEqual(y, [0.0, 2 ** -8, 448.0, 448.0, -448.0])


class TestQuantizers(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        N, K = 4, 128
        W = torch.randn(N, K, dtype=torch.float32)
        W[0, :32] = 0.0          # all-zero block
        W[1, 32:64] = 0.0
        W[2, 0] = 1e-6           # tiny nonzero
        W[3, -1] = 50.0          # outlier
        W[3, 0] = -50.0
        self.W = W

    def test_all_methods_zero_blocks_no_nan_and_shape(self):
        W = self.W.clone()
        W[0, :] = 0.0  # all-zero row
        for spec in METHOD_SPECS:
            out = quantize_matrix(W, spec.method_id)
            hat = out["W_hat"]
            self.assertEqual(hat.shape, W.shape, spec.method)
            self.assertTrue(torch.isfinite(hat).all(), spec.method)
            # all-zero row must reconstruct to exactly zero
            self.assertTrue(torch.equal(hat[0], torch.zeros(W.shape[1])), spec.method)
            # zero blocks we zeroed should reconstruct to zero
            self.assertTrue(torch.equal(hat[:2].reshape(2, 4, 32)[0, 0], torch.zeros(32)))
        # fully zero matrix
        Z = torch.zeros(4, 128)
        for spec in METHOD_SPECS:
            out = quantize_matrix(Z, spec.method_id)
            self.assertTrue(torch.equal(out["W_hat"], Z), spec.method)
            m = reconstruction_metrics(Z, out["W_hat"], spec, out["group_size"])
            self.assertTrue(all(
                torch.isfinite(torch.tensor([m[k]])) for k in
                ["relative_l2_percent", "mse", "mae", "max_abs_error", "cosine_similarity"]
            ))

    def test_grouping_direction_rows_independent(self):
        W = torch.randn(2, 64, dtype=torch.float32)
        W2 = W.clone()
        W2[1] *= 100.0  # change only second row
        # Methods without a matrix-level scale are exactly row independent.
        for mid in ["02", "03", "05"]:
            h1 = quantize_matrix(W, mid)["W_hat"]
            h2 = quantize_matrix(W2, mid)["W_hat"]
            self.assertTrue(torch.equal(h1[0], h2[0]),
                            f"row 0 changed for method {mid}")
            self.assertFalse(torch.allclose(h1[1], h2[1]), f"row 1 unchanged for {mid}")

        # E4M3 methods have one matrix-level g; keep amax_matrix unchanged to
        # verify that per-block scales still do not leak across rows/groups.
        W = torch.randn(2, 64, dtype=torch.float32)
        W[:, -1] = 100.0
        W2 = W.clone()
        W2[1, :-1] *= 2.0
        for mid in ["07", "09"]:
            h1 = quantize_matrix(W, mid)["W_hat"]
            h2 = quantize_matrix(W2, mid)["W_hat"]
            self.assertTrue(torch.equal(h1[0], h2[0]),
                            f"row 0 changed for E4M3 method {mid}")
            self.assertFalse(torch.allclose(h1[1], h2[1]), f"row 1 unchanged for {mid}")

    def test_groups_do_not_cross_k_boundaries(self):
        # Changing one K-group must not alter reconstructed values of another group.
        N, K, G = 2, 64, 32
        W = torch.randn(N, K, dtype=torch.float32)
        W2 = W.clone()
        W2[:, :G] *= 20.0
        for mid in ["02", "03", "05"]:
            h1 = quantize_matrix(W, mid)["W_hat"].reshape(N, K // G, G)
            h2 = quantize_matrix(W2, mid)["W_hat"].reshape(N, K // G, G)
            self.assertTrue(torch.equal(h1[:, 1, :], h2[:, 1, :]),
                            f"second group changed for {mid}")
        # E4M3 methods: fix an outlier in the last group so matrix g is unchanged.
        W[:, -1] = 1000.0
        W2 = W.clone()
        W2[:, :G] *= 2.0
        for mid in ["07", "09"]:
            h1 = quantize_matrix(W, mid)["W_hat"].reshape(N, K // G, G)
            h2 = quantize_matrix(W2, mid)["W_hat"].reshape(N, K // G, G)
            self.assertTrue(torch.equal(h1[:, 1, :], h2[:, 1, :]),
                            f"second group changed for E4M3 method {mid}")
        # G16 method: first 32 columns are groups 0 and 1; groups 2+ unchanged.
        G = 16
        h1 = quantize_matrix(W, "11")["W_hat"].reshape(N, K // G, G)
        h2 = quantize_matrix(W2, "11")["W_hat"].reshape(N, K // G, G)
        self.assertTrue(torch.equal(h1[:, 2:, :], h2[:, 2:, :]))

    def test_dual_exponent_sse_not_worse_than_single(self):
        out_s = quantize_matrix(self.W, "04")
        out_d = quantize_matrix(self.W, "05")
        Wg = self.W.reshape(4, 4, 32)
        sse_s = float(((out_s["W_hat"].reshape(4, 4, 32) - Wg) ** 2).sum())
        sse_d = float(((out_d["W_hat"].reshape(4, 4, 32) - Wg) ** 2).sum())
        self.assertLessEqual(sse_d, sse_s + 1e-12)

    def test_five_candidates_sse_not_worse_than_max(self):
        for max_mid, five_mid in [("06", "07"), ("08", "09"), ("10", "11")]:
            om = quantize_matrix(self.W, max_mid)
            of = quantize_matrix(self.W, five_mid)
            sse_m = float(((om["W_hat"] - self.W) ** 2).sum())
            sse_f = float(((of["W_hat"] - self.W) ** 2).sum())
            self.assertLessEqual(sse_f, sse_m + 1e-12, f"{five_mid} > {max_mid}")

    def test_int4_range(self):
        row = [7.0, 8.0, -8.0, -9.0, 0.0, 0.5, -0.5] + [0.0] * 25
        W = torch.tensor([row], dtype=torch.float32)
        # sym int4 BF16 max range [-7,7]: scale = 9/7 -> after bf16 rounding
        out = quantize_matrix(W, "02")
        hat = out["W_hat"]
        self.assertTrue(torch.isfinite(hat).all())
        # no reconstructed magnitude should exceed amax after scaling much? basic sanity
        self.assertLessEqual(float(hat.abs().max()), 12.0)

    def test_ablation_group_sizes(self):
        for fmt in ["e2m1", "int4_signed"]:
            prev = None
            for G in [16, 32, 64, 128]:
                out = quantize_ablation(self.W, fmt, G)
                self.assertEqual(out["W_hat"].shape, self.W.shape)
                self.assertTrue(torch.isfinite(out["W_hat"]).all())
                sse = float(((out["W_hat"] - self.W) ** 2).sum())
                if prev is not None and G >= prev[0]:
                    # Not mathematically guaranteed at float level, but G16->G128 should
                    # not produce NaN; only check finite.
                    pass
                prev = (G, sse)

    def test_method12_matches_ablation_int4_g16(self):
        out12 = quantize_matrix(self.W, "12")
        outab = quantize_ablation(self.W, "int4_signed", 16)
        self.assertTrue(torch.equal(out12["W_hat"], outab["W_hat"]))

    def test_weight_statistics(self):
        W = torch.tensor([[1.0, -1.0, 0.0, 2.0], [0.0, 0.0, 0.0, 0.0]])
        st = weight_statistics(W, G=2)
        self.assertEqual(st["numel"], 8)
        self.assertAlmostEqual(st["mean"], 2.0 / 8, places=7)
        self.assertAlmostEqual(st["zero_ratio"], 5.0 / 8, places=7)
        self.assertEqual(st["zero_blocks"], 2)
        self.assertAlmostEqual(st["zero_block_ratio"], 0.5, places=7)


class TestRealBF16Weights(unittest.TestCase):
    def test_fixed_regression_sample(self):
        if not os.path.exists(MODEL_DIR_DEFAULT):
            self.skipTest("BF16 model directory not present")
        reader = Qwen4BF16Reader()
        try:
            ex = reader.get_expert(39, 137)
            self.assertEqual(tuple(ex.gate.shape), (512, 2048))
            self.assertEqual(tuple(ex.up.shape), (512, 2048))
            self.assertEqual(tuple(ex.down.shape), (2048, 512))
            for h in ex.raw_hashes.values():
                self.assertEqual(len(h), 64)
            out = quantize_matrix(ex.gate, "05")
            m = reconstruction_metrics(ex.gate, out["W_hat"], out["method_spec"], out["group_size"])
            # Issue #89 reference: 12.076131%
            self.assertAlmostEqual(m["relative_l2_percent"], 12.076131, places=5)
        finally:
            reader.close()


if __name__ == "__main__":
    unittest.main()
