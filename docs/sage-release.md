# 04B · 八卡部署 Sage-S2.1

[入门目录](../README.md) · [发布原文](https://github.com/ccf-ai-infra/kernvane/releases/tag/v0.33.0-kernvane.1) · [压测流程](developing/production_serving_benchmark.md)

**适用条件** · 单节点 8 × MetaX C550、TP8、Sage-S2.1-Flash-W8A8。只有部分资源时，可先用[无卡预览](start-here.md)比较配置。

## 选一项可比较的结果

| 发布版场景 | 参考值 | 需要控制的条件 |
| --- | --- | --- |
| 512K 峰值 Decode | 636.0 tok/s | 单并发，TPOT 1.57 ms |
| 512K 冷启动 Prefill | 45.85 s | 4096 分块，确认没有前缀命中 |
| 502K 前缀命中 | TTFT 2.67 s | 501,760 个 token 已缓存于 HBM |

冷请求和热请求要分组记录。短请求只能说明服务可用，无法复现上表。

## 启动发布版的 Coding Agent 配置

按[构建步骤](install.md)准备 `f7ccfbb` 的三个 wheel，沿用[环境准备](setup.md)中设置的 Sage 权重目录。检查设备分配以及[多卡安全要求](developing/metax_c550_kernel_safety.md)。

```bash
mx-smi
SAGE_DIR="${MODEL_DIR:?Set MODEL_DIR first}"
python -m vllm_metax.ops._build --all --install
python tools/kernvane.py serve --model "$SAGE_DIR" --port 8100 \
  --profile sage21-agent-tp8-fast -- --served-model-name sage21-w8a8 \
  --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm47
```

在另一终端打开[请求示例](first-request.md)，将端口改为 `8100`、模型名改为 `sage21-w8a8`。检查启动日志中的 TP、KV 格式、图模式和调度选项。手动设置的环境变量可能覆盖[预设](developing/serve_profiles.md)。

## 比较 Adaptive-K 与动态 k

1. 先用 `sage21-agent-tp8` 跑固定的一组代码修改请求，再用 `sage21-agent-tp8-fast` 重跑。每轮正常退出并确认设备释放。
2. 固定提示词、采样参数、输出上限、并发和缓存状态。先检查输出与错误数，再比较每秒生成 token 数和平均接受长度。
3. 记录两轮的提交、环境、实际生成长度和重复次数。发布页的 377.1 tok/s 来自单并发、512 token 的文件重构任务。更换语料后应单独报告自己的结果。

**下一步** · [05 调用 API](first-request.md) · [07 对照基线](benchmark.md)
