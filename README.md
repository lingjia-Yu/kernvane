# Kernvane

Kernvane is an inference performance engineering project on the MetaX MACA
stack. It carries a pinned vLLM engine and the MetaX backend in one repository,
and adds opt-in Prefill and Decode paths that are validated one at a time
against an unmodified baseline.

It builds on the [MetaX plugin](https://github.com/MetaX-MACA/vLLM-metax); it is
not an official MetaX release and not a fork of the vLLM core repository.

[Performance Dashboard](https://ccf-ai-infra.github.io/kernvane/) | [Publication guide](docs/performance/README.md)

## 开发者入门 · Getting Started

第一次部署？先确认你有哪种设备和权重。已有推理服务可以直接从第 05 步开始。

| 步骤 | 任务 | 完成标志 |
| --- | --- | --- |
| 01 | [认识 Kernvane](docs/start-here.md) | 无需 GPU，读懂一次请求和启动计划 |
| 02 | [准备环境](docs/setup.md) | 确定模型、代码版本和运行时 |
| 03 | [构建与安装](docs/install.md) | 核对三个 wheel 的版本 |
| 04 | [Qwen4-35B-A3B · 单卡入门](docs/qwen4-start.md) 或 [Sage-S2.1 · 八卡进阶](docs/sage-release.md) | 选一个案例，在本机启动服务 |
| 05 | [调用 API](docs/first-request.md) | 收到第一条生成结果 |
| 06 | [接入 Agent](docs/agent.md) | 完成一次工具调用和结果回传 |
| 07 | [测量性能](docs/benchmark.md) | 记录请求耗时，区分冷、热缓存 |
| 08 | [排查问题](docs/troubleshooting.md) | 定位第一个失败步骤 |

**模型开发者**可先看 [Qwen4 单卡基线 #72](https://github.com/ccf-ai-infra/kernvane/issues/72)，该实验依赖特定权重和额外适配。
**性能工程师**可从 [Sage 发布配置](docs/sage-release.md) 开始。
**算子开发者**可直接[跟踪 QSA Prefill 的实现](docs/kernel-start.md)。

## Contents

- `engine/` — vLLM `v0.33.0` source, pinned at `4ba787e`
- `vllm_metax/` — the MetaX backend, based on `v0.33.0-dev` at `e99d9b5`
- `packages/kernvane-kernels/` — standalone MetaX native GPU kernel library
  (`kda_decode_fused`, `wave64_radix_topk`, `int8_paged_mqa`)
- `tools/kernvane.py` — `env` / `deps` / `plan` / `build` / `serve` launcher
  that prepares an environment over the installed image runtime, exports the
  tracked source and builds all three wheels (`vllm`, `vllm-metax`,
  `kernvane-kernels`) from one commit
- `tests/` — operator parity, dispatch-guard and contract tests
- `docs/developing/` — build, C550 safety, roofline optimization and model guides

`kernvane.lock.json` records the upstream commits and the build runtimes: one
`validated` runtime, which is the default, and any number of `dev` runtimes.
The engine keeps its own license and checks; the repository hooks exclude
`engine/` so they do not rewrite imported source.

## Quick start

All three wheels (`vllm`, `vllm-metax`, and `kernvane-kernels`) are built from
the same commit, against the validated runtime in
the lock (Python 3.11 or 3.12, MetaX Torch `2.13.0+metax3.10.1.3`, the MetaX
SDK, `cmake_maca` on `PATH`, and `requirements/build.txt`). The default build
uses the precompiled provider; add `--provider source` to both commands to
build the backend kernels from source instead. Keep the wheel directory
outside the checkout and empty.

```sh
python tools/kernvane.py plan
python tools/kernvane.py build --output ../kernvane-wheels --jobs 2
python -m pip install --no-index --no-deps ../kernvane-wheels/*.whl
python -m pip check
```

A `dev` runtime from the lock is selected with `--runtime`. The
[stack guide](docs/developing/kernvane_stack.md) describes the environment,
dependency and provider setup it needs.

Smoke test on an allocated device, with a read-only checkpoint already on the
machine (the launcher binds to loopback by default):

```sh
python tools/kernvane.py serve --model "$MODEL_DIR" --port 18000 -- \
  --served-model-name local --dtype bfloat16 --language-model-only \
  --max-model-len 2048 --max-num-seqs 1 --block-size 1024
```

Check `/health`, then one small completion, and confirm the device is released
on exit. The full procedure, including the provider and driver setup that must
come from the MetaX environment, is in
[docs/developing/kernvane_stack.md](docs/developing/kernvane_stack.md).

## Documentation and Optimization Guides

- [Stack & build guide](docs/developing/kernvane_stack.md) — runtime matrix,
  dependencies and wheel build workflow
- [C550 kernel & P2P safety guide](docs/developing/metax_c550_kernel_safety.md) —
  watchdog rules, staged bring-up and driver health checks
- [C550 roofline & kernel optimization guide](docs/developing/metax_c550_optimization_guide.md) —
  measured hardware limits, active kernel portfolio and verified negative proofs
- [GLM-5 Next / Sage21 guide](docs/developing/model/glm5next.md) — latest 8× C550
  TP8 Decode/Prefill/`mmlu_pro` baselines, environment switches and Mooncake
  512K prefix Store

## Branches

- `baseline-v0.33.0-dev-20261204` pins the unmodified upstream baseline and does
  not move.
- `main` is the integration branch; optimization work arrives through pull
  requests against it.
- `perf/*` branches carry candidates under evaluation.

## Contributing

Read [AGENTS.md](AGENTS.md) before opening a change, and
[CONTRIBUTING.md](CONTRIBUTING.md) for the general workflow. In short:
`pre-commit run --all-files` must pass on the submitted tree, pull request
descriptions are written in English, and evidence must be reproducible without
internal paths, credentials or environment details.

```sh
python -m pytest -q tests/attention
```

## License

Apache-2.0, as found in the [LICENSE](./LICENSE) file. The repository contains
vLLM and vLLM-metax source under the same license; their upstream notices and
source identities are retained. The baseline is imported as a single root
commit; `kernvane.lock.json` pins the upstream commits and the expected build
runtime.
