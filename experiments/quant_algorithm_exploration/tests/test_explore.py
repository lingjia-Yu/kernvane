import os
import sys
import unittest

import torch

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import explore_core as ec
import sign_bit_codec as sbc


class TestRoundingCodec(unittest.TestCase):
    def test_e2m1_codes_and_negative_zero(self):
        vals = torch.tensor([0.0, -0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, 7.0,
                             -0.75, -1.75, -3.5, -6.0, -7.0], dtype=torch.float32)
        v, c = ec.e2m1_round_code(vals)
        codes = c.tolist()
        self.assertEqual(codes[0], 0)       # +0
        self.assertEqual(codes[1], 8)       # -0
        self.assertEqual(codes[2], 0)       # 0.25 -> 0 even
        self.assertEqual(codes[3], 2)       # 0.75 -> 1.0 code2
        self.assertEqual(codes[4], 2)       # 1.25 -> 1.0 code2
        self.assertEqual(codes[5], 4)       # 1.75 -> 2.0 code4
        self.assertEqual(codes[6], 4)       # 2.5 -> 2.0 code4
        self.assertEqual(codes[7], 6)       # 3.5 -> 4.0 code6
        self.assertEqual(codes[8], 6)       # 5.0 -> 4.0 code6
        self.assertEqual(codes[9], 7)       # 6.0 -> 6 code7
        self.assertEqual(codes[10], 7)      # saturate
        self.assertEqual(codes[11], 10)     # -1.0: sign8|mag2
        self.assertEqual(codes[12], 12)     # -2.0
        self.assertEqual(codes[13], 14)
        self.assertEqual(codes[14], 15)
        self.assertEqual(codes[15], 15)
        dec = ec.e2m1_decode_codes(c)
        self.assertTrue(torch.allclose(dec, v, atol=0, rtol=0))
        # roundtrip all 16 codes
        allc = torch.arange(16, dtype=torch.uint8)
        d = ec.e2m1_decode_codes(allc)
        v2, c2 = ec.e2m1_round_code(d)
        # code 8 (-0) preserves sign bit through code path
        self.assertEqual(int(c2[8].item()), 8)

    def test_e4m3_codebook_roundtrip_and_max(self):
        codes = torch.arange(127, dtype=torch.uint8)
        vals = ec.e4m3fn_decode_codes(codes)
        v2, c2 = ec.e4m3fn_round_code(vals)
        self.assertTrue(torch.equal(codes, c2))
        self.assertTrue(torch.equal(vals, v2))
        self.assertEqual(float(vals[126].item()), 448.0)
        # max finite scale packing
        x = torch.tensor([448.0, 500.0, 0.0, 2.0**-10], dtype=torch.float32)
        v3, c3 = ec.e4m3fn_round_code(x)
        self.assertEqual(int(c3[0].item()), 126)
        self.assertEqual(int(c3[1].item()), 126)
        self.assertEqual(int(c3[2].item()), 0)
        self.assertEqual(int(c3[3].item()), 0)


class TestBlockQuantAndGranularity(unittest.TestCase):
    def test_granularity_dedup(self):
        for K, counts in [(2048, {16: 7, 32: 7, 64: 6}), (512, {16: 6, 32: 6, 64: 5})]:
            for G, expected in counts.items():
                sp = ec.valid_granularities(4, K, G)
                self.assertEqual(len(sp), expected, (K, G, [s["name"] for s in sp]))
                names = [s["name"] for s in sp]
                self.assertEqual(len(names), len(set(names)))
                # check dedup aliases
                if K == 512:
                    row = [s for s in sp if s["name"] == "row"][0]
                    self.assertIn("chunk_512", row["aliases"])
                if G == 64:
                    c64 = [s for s in sp if s["name"] == "chunk_64"][0]
                    self.assertIn("base_block", c64["aliases"])
        # base block 16 distinct from chunk_64 for G16
        sp16 = ec.valid_granularities(4, 2048, 16)
        self.assertIn("base_block", [s["name"] for s in sp16])
        self.assertIn("chunk_64", [s["name"] for s in sp16])

    def test_block_quantize_matches_previous_fixed_codecs(self):
        old_src = "/data/experiments/issue89_weight_quant/src"
        if not os.path.isdir(old_src):
            self.skipTest("previous src unavailable")
        if old_src not in sys.path:
            sys.path.insert(0, old_src)
        from quantizers import quantize_ablation  # type: ignore
        torch.manual_seed(123)
        W = torch.randn(8, 256, dtype=torch.float32)
        # add outliers / zeros
        W[0, 0] = 50.0
        W[1, 16:32] = 0.0
        for fmt in ["e2m1", "int4_signed"]:
            for G in [16, 32, 64]:
                g_i, g_f = ec.matrix_scales(W, "independent")
                g = g_i if fmt == "int4_signed" else g_f
                res = ec.quantize_blocks(W, fmt, G, g)
                old = quantize_ablation(W, fmt, G)["W_hat"]
                self.assertTrue(torch.allclose(res["hat"], old, atol=1e-7, rtol=0),
                                (fmt, G, float((res["hat"] - old).abs().max())))
                self.assertEqual(res["hat"].shape, W.shape)
                self.assertEqual(res["scale_codes"].shape, (8, 256 // G))
                self.assertEqual(res["weight_codes"].shape, (8, 256 // G, G))

    def test_selection_units_and_tie_rule(self):
        N, K, G = 2, 64, 16
        # sse_int4/fp4 shape [N, ng=4]
        sse_i = torch.tensor([[10.0, 10.0, 10.0, 10.0], [10.0, 10.0, 10.0, 10.0]])
        sse_f = torch.tensor([[5.0, 10.0, 5.0, 10.0], [20.0, 20.0, 20.0, 20.0]])
        # base block: block-level choose: [F, tie->I, F, tie->I], [I,I,I,I]
        mask, info = ec.choose_format_per_unit(sse_i, sse_f, N, K, G, "base_block")
        self.assertEqual(mask[0].tolist(), [True, False, True, False])
        self.assertEqual(mask[1].tolist(), [False, False, False, False])
        self.assertEqual(info["units"], 8)
        self.assertEqual(info["unit_fp4_count"], 2)
        # row: row0 sum int4=40 fp4=30 -> FP4; row1 int4=40 fp4=80 -> INT4
        mask, info = ec.choose_format_per_unit(sse_i, sse_f, N, K, G, "row")
        self.assertEqual(mask[0].tolist(), [True, True, True, True])
        self.assertEqual(mask[1].tolist(), [False, False, False, False])
        self.assertEqual(info["units"], 2)
        # matrix: int4 total80 fp4 total110 -> INT4
        mask, info = ec.choose_format_per_unit(sse_i, sse_f, N, K, G, "matrix")
        self.assertFalse(mask.any().item())
        self.assertEqual(info["units"], 1)

    def test_block_feature_gain_stats(self):
        W = torch.randn(2, 64)
        W[0, 0] = 100.0
        N, K, G = 2, 64, 16
        g_i, g_f = ec.matrix_scales(W, "independent")
        ri = ec.quantize_blocks(W, "int4_signed", G, g_i)
        rf = ec.quantize_blocks(W, "e2m1", G, g_f)
        st = ec.block_feature_and_gain(W, G, ri["block_sse"], rf["block_sse"])
        self.assertEqual(st["n_blocks"], 8)
        self.assertGreaterEqual(st["top1_gain_share"], 0.0)
        self.assertLessEqual(st["top1_gain_share"], 1.0)
        self.assertFalse(torch.isnan(torch.tensor(st["spearman_ratio_gain"])))


class TestSignBitCodec(unittest.TestCase):
    def test_scale_byte_lossless_and_max(self):
        codes = torch.arange(127, dtype=torch.uint8)
        for tag in [0, 1]:
            tags = torch.full_like(codes, tag)
            enc = sbc.encode_scale_byte(codes, tags)
            self.assertTrue(bool(((enc >> 7) == tag).all().item()))
            tag2, code2 = sbc.decode_scale_byte(enc)
            self.assertTrue(torch.equal(code2, codes))
            self.assertTrue(bool((tag2 == tag).all().item()))
        enc0 = sbc.encode_scale_byte(torch.tensor([126], dtype=torch.uint8), torch.tensor([0], dtype=torch.uint8))
        enc1 = sbc.encode_scale_byte(torch.tensor([126], dtype=torch.uint8), torch.tensor([1], dtype=torch.uint8))
        self.assertEqual(int(enc0.item()), 0x7E)
        self.assertEqual(int(enc1.item()), 0xFE)
        z0 = sbc.encode_scale_byte(torch.tensor([0], dtype=torch.uint8), torch.tensor([0], dtype=torch.uint8))
        z1 = sbc.encode_scale_byte(torch.tensor([0], dtype=torch.uint8), torch.tensor([1], dtype=torch.uint8))
        self.assertEqual(int(z0.item()), 0x00)
        self.assertEqual(int(z1.item()), 0x80)
        with self.assertRaises(ValueError):
            sbc.encode_scale_byte(torch.tensor([127], dtype=torch.uint8), torch.tensor([0], dtype=torch.uint8))

    def test_pack_unpack_block_sizes_and_codes(self):
        for G in [16, 32, 64]:
            N, ng = 2, 3
            codes = (torch.arange(N * ng * G, dtype=torch.int64) % 16).reshape(N, ng, G).to(torch.uint8)
            scale_codes = torch.arange(N * ng, dtype=torch.uint8).reshape(N, ng) % 127
            tags = (torch.arange(N * ng).reshape(N, ng) % 2).to(torch.uint8)
            packed = sbc.pack_blocks(codes, scale_codes, tags)
            self.assertEqual(packed.shape[-1], G // 2 + 1)
            self.assertEqual(G // 2 + 1, {16: 9, 32: 17, 64: 33}[G])
            up = sbc.unpack_blocks(packed, G)
            self.assertTrue(torch.equal(up["weight_codes"], codes))
            self.assertTrue(torch.equal(up["scale_codes"], scale_codes))
            self.assertTrue(torch.equal(up["format_tags"], tags))

    def test_negative_zero_and_extreme_codes_roundtrip(self):
        # INT4 boundary codes and E2M1 negative-zero / saturation codes, alternating blocks
        G = 32
        N, ng = 1, 2
        int4_codes = torch.tensor([8, 15, 0, 7, 9, 14, 1, 6] * 4, dtype=torch.uint8)
        fp4_codes = torch.tensor([8, 0, 7, 15, 1, 2, 14, 6] * 4, dtype=torch.uint8)  # includes -0, +0, ±6
        codes = torch.stack([int4_codes, fp4_codes], dim=0).reshape(1, 2, G)
        scale_codes = torch.tensor([[126, 0]], dtype=torch.uint8)  # max finite 448 and zero scale
        tags = torch.tensor([[0, 1]], dtype=torch.uint8)
        packed = sbc.pack_blocks(codes, scale_codes, tags)
        up = sbc.unpack_blocks(packed, G)
        self.assertTrue(torch.equal(up["weight_codes"], codes))
        self.assertTrue(torch.equal(up["scale_codes"], scale_codes))
        self.assertTrue(torch.equal(up["format_tags"], tags))

    def test_pack_unpack_reconstruct_matches_float_mixed(self):
        torch.manual_seed(42)
        for G in [16, 32, 64]:
            W = torch.randn(4, 512, dtype=torch.float32)
            W[0, :32] = 0.0
            W[1, 0] = -0.0
            W[2, 3] = 25.0
            g_i, g_f = ec.matrix_scales(W, "independent")
            ri = ec.quantize_blocks(W, "int4_signed", G, g_i)
            rf = ec.quantize_blocks(W, "e2m1", G, g_f)
            mask, _ = ec.choose_format_per_unit(ri["block_sse"], rf["block_sse"], 4, 512, G, "base_block")
            W_hat = ec.compose_mixed_hat(ri["hat"], rf["hat"], mask)
            packed = sbc.pack_mixed_from_block_results(ri, rf, mask, G)
            self.assertEqual(packed.shape[-1], G // 2 + 1)
            amax = float(W.abs().max().item())
            raw = sbc.pack_amax_fp32(amax)
            self.assertEqual(len(raw), 4)
            amax2 = sbc.unpack_amax_fp32(raw)
            W_dec = sbc.reconstruct_from_packed(packed, G, amax2)
            self.assertTrue(torch.allclose(W_dec, W_hat, atol=1e-7, rtol=0),
                            (G, float((W_dec - W_hat).abs().max())))
            # independent pure-Python reference check on first row blocks
            row0 = [[int(x) for x in packed[0, j].tolist()] for j in range(packed.shape[1])]
            ref = sbc.unpack_reference_python([ [bytes(r) for r in row0] ], G, amax2)[0]
            ref_t = torch.tensor(ref, dtype=torch.float32).reshape(512)
            self.assertTrue(torch.allclose(ref_t, W_dec[0], atol=1e-6, rtol=0))

    def test_amax_derived_scales_match_independent_candidates(self):
        torch.manual_seed(7)
        W = torch.randn(2, 64, dtype=torch.float32)
        G = 32
        g_i, g_f = ec.matrix_scales(W, "independent")
        amax = float(W.abs().max().item())
        self.assertAlmostEqual(float(g_i.item()), amax / (448.0 * 7.0), places=7)
        self.assertAlmostEqual(float(g_f.item()), amax / (448.0 * 6.0), places=7)
        # zero matrix
        Z = torch.zeros(2, 64)
        gi0, gf0 = ec.matrix_scales(Z, "independent")
        self.assertEqual(float(gi0.item()), 0.0)
        self.assertEqual(float(gf0.item()), 0.0)
        ri = ec.quantize_blocks(Z, "int4_signed", G, gi0)
        rf = ec.quantize_blocks(Z, "e2m1", G, gf0)
        self.assertTrue(torch.equal(ri["hat"], Z))
        self.assertTrue(torch.equal(rf["hat"], Z))


class TestOutlierAdaptive(unittest.TestCase):
    def test_oa_clip_sse_not_worse_than_five(self):
        torch.manual_seed(9)
        W = torch.randn(4, 256, dtype=torch.float32)
        W[0, 0] = 30.0
        W[1, 10:40] = 0.0
        G = 32
        g_i, _ = ec.matrix_scales(W, "independent")
        base = ec.quantize_blocks(W, "int4_signed", G, g_i, ec.FIVE_CANDIDATES)
        clip = ec.quantize_int4_oa_clip(W, G)
        sse_base = float(((base["hat"] - W) ** 2).sum())
        sse_clip = float(((clip["hat"] - W) ** 2).sum())
        self.assertLessEqual(sse_clip, sse_base + 1e-5)

    def test_oa_sparse_storage_and_finite(self):
        torch.manual_seed(11)
        W = torch.randn(3, 64, dtype=torch.float32)
        G = 32
        for k in [1, 2]:
            res = ec.quantize_int4_oa_sparse(W, G=G, k=k)
            self.assertEqual(res["hat"].shape, W.shape)
            self.assertTrue(torch.isfinite(res["hat"]).all())
            self.assertAlmostEqual(res["outlier_bits_per_block"], k * (5 + 16))
            expected_meta = (3 * 64 // G) + 4 + (3 * 64 // G) * ((k * 21 + 7) // 8)
            self.assertEqual(res["total_metadata_bytes"], expected_meta)
            self.assertAlmostEqual(res["theoretical_bits_per_weight"],
                                   res["total_storage_bytes"] * 8.0 / W.numel(), places=10)

    def test_adaptive_group_size(self):
        torch.manual_seed(13)
        W = torch.randn(4, 512, dtype=torch.float32)
        W[0, 0] = 20.0
        res = {}
        g_i, _ = ec.matrix_scales(W, "independent")
        for G in [16, 32, 64]:
            res[G] = ec.quantize_blocks(W, "int4_signed", G, g_i)
        for lam in [0.0, 0.1, 0.5]:
            out = ec.adapt_group_size(W, res, "row", lam)
            self.assertEqual(out["W_hat"].shape, W.shape)
            self.assertTrue(torch.isfinite(out["W_hat"]).all())
            self.assertEqual(sum(out["chosen_G_counts"].values()), 4)
            self.assertGreater(out["total_storage_bytes"], W.numel() // 2)


if __name__ == "__main__":
    unittest.main()
