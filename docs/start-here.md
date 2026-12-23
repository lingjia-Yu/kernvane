# Kernvane × MetaX C550 开发者文档总览

这套文档面向第一次在沐曦（MetaX）GPU 上部署 Qwen4 的开发者。目标是在一张 **MetaX C550（64 GiB）** 上，从源码构建、准备权重、启动服务，最后成功发送第一条推理请求并得到模型回答。

## 快速导航

| 文档 | 类型 | 什么时候读 |
| --- | --- | --- |
| [Tutorial · 从源码到第一条回答](./tutorial-qwen4-c550.md) | Tutorial（学习导向，从头动手） | 第一次部署，需要按步骤跑通全流程 |
| [How-to Guide · 完整基线、配置适配与排错](./how-to-qwen4-c550.md) | How-to（任务导向，解决具体问题） | 已经跑通基础流程，需要开启完整基线、排查错误、重启或升级 |
| [Explanation · Kernvane 的技术创新与工程难点](./explanation-kernvane.md) | Explanation（理解导向，解释原理与取舍） | 想弄懂 Kernvane 为什么存在、优化了什么、难在哪里 |

**按阶段直接跳转（Tutorial）：**

- [Phase 0 · 准备 C550 容器并连接（已有容器可跳过）](./tutorial-qwen4-c550.md#phase-0)
- [Phase 1 · 检查设备、源码和权重需求](./tutorial-qwen4-c550.md#phase-1)
- [Phase 2 · 创建 PyTorch 环境并验证 GPU](./tutorial-qwen4-c550.md#phase-2)
- [Phase 3 · 让 CMake 找到沐曦版 PyTorch 和工具链](./tutorial-qwen4-c550.md#phase-3)
- [Phase 4 · 构建 Kernvane、安装依赖与准备权重](./tutorial-qwen4-c550.md#phase-4)
- [Phase 5 · 启动单卡 Qwen4 服务](./tutorial-qwen4-c550.md#phase-5)
- [Phase 6 · 发送第一条推理请求并验证回答](./tutorial-qwen4-c550.md#phase-6)

**按主题直接跳转（How-to / Explanation）：**

- [如何启用 Issue #72 的完整单卡基线配置](./how-to-qwen4-c550.md#full-baseline)
- [如何适配当前 Kernvane 无法直接识别的模型配置](./how-to-qwen4-c550.md#config-adapt)
- [如何排查常见启动错误](./how-to-qwen4-c550.md#troubleshooting)
- [如何停止、重启和升级服务](./how-to-qwen4-c550.md#lifecycle)
- [Kernvane 是什么、解决了什么问题](./explanation-kernvane.md#why)
- [Kernvane 的主要创新与突破难点](./explanation-kernvane.md#innovation)

## 文档覆盖范围

```text
start-here.md（本页：总览与入口）
├── tutorial-qwen4-c550.md   ← 第一次部署：从环境检查到第一条回答
├── how-to-qwen4-c550.md     ← 进阶任务：完整基线、配置适配、排错、生命周期
└── explanation-kernvane.md  ← 原理说明：架构、技术创新、工程难点
```

- **Tutorial** 只关心“怎样从头做成”：给出可直接复制的命令、每个命令的目的、预期输出和验收点。
- **How-to** 假设你已经完成 Tutorial 的基础流程，面向具体任务：开启完整基线、适配模型配置、排查报错、重启与升级。
- **Explanation** 不提供操作步骤，负责解释 Kernvane 的架构、关键优化以及为什么这些优化在 C550 上困难。

## 本次验证环境与结论

| 项目 | 本次环境 |
| --- | --- |
| GPU | 1 × MetaX C550，64 GiB HBM |
| 镜像 Python | 3.12.11（原镜像 Torch 为 2.10 系列） |
| MACA SDK | 3.9.0.31 |
| 新建 venv PyTorch | `2.13.0+metax3.10.1.3` |
| Kernvane 提交 | `0f80501a10b4a6b3b0026a0b365552d56dc60ed9`（上游 main） |
| 权重 | `Apsara-Stack/Qwen4-35B-A3B-INT8`（ModelScope，约 79.3 GB） |
| Kernel provider | `precompiled` |

本次实际验证到：

- 构建并安装三个 Kernvane wheel（`vllm`、`vllm_metax`、`kernvane_kernels`）；
- 安装 Torch 2.13 对应的沐曦私有算子包和公共运行时依赖；
- 从 ModelScope 下载并校验 INT8 权重；
- 启动简化配置的单卡服务，`/health` 返回 200，并成功发送第一条 `/v1/chat/completions` 请求得到回答；
- 完整 Issue #72 配置只验证到服务启动和 `/health` 返回 200，**没有重新复测性能数据**。

> Issue #72 中的性能数字（489K 冷 Prefill、32 并发吞吐、CPU Offload 等）是组内参考基线，来自不同的环境配置。本文在 Explanation 中引用这些数据时会明确标注“参考基线”，不会把它们写成当前环境的实测结果。

## 推荐阅读顺序

1. 第一次接触：从 [Tutorial](./tutorial-qwen4-c550.md) 开始，按 Phase 0 → Phase 6 顺序执行（已经连接好 C550 容器可从 Phase 1 开始）。
2. 想直接跳到某个阶段：使用上方的阶段链接。
3. 遇到报错、需要开完整基线或升级：查 [How-to Guide](./how-to-qwen4-c550.md)。
4. 想知道这些优化为什么存在、项目难在哪里：读 [Explanation](./explanation-kernvane.md)。

相关旧记录与参考：

- [容器准备与 SSH 登录记录](./qwen4-c550-setup.md)
- [Issue #72：单卡 Qwen4 基线](https://github.com/ccf-ai-infra/kernvane/issues/72)
- [项目仓库](https://github.com/ccf-ai-infra/kernvane)
