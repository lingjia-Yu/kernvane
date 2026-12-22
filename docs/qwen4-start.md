# 04A · 单卡部署 Qwen4-35B-A3B

[入门目录](../README.md) · [环境](setup.md) · [安装](install.md) · [另一案例 · Sage](sage-release.md)

**目标** · 用一张 C550 完成一次短文本生成，再决定是否复现长上下文。以下以 [Issue #72](https://github.com/ccf-ai-infra/kernvane/issues/72) 为参考。启动示例经过简化，尚未在本 fork 上实机验证。

## 开始前先确认三件事

1. **权重**。实测使用 `Qwen4-35B-A3B-Apsara-INT8-MTP1207-exp`。A3B 描述每个 token 激活的参数量。完整 BF16 权重粗估约 65 GiB，单卡 64 GiB 还需要给缓存和临时计算留空间。下方 `--dtype bfloat16` 控制计算精度，不会将普通权重转换成 INT8。
2. **分词器**。实验依赖 [vLLM #71659](https://github.com/vllm-project/vllm/pull/71659) 的 Qwen4Renderer 和 `--tokenizer-mode qwen4`。检查与镜像配套的引擎。当前 fork 的基础提交 `2b0459f` 未找到该实现。
3. **缓存**。#72 还对模型侧的本地 OffloadingConnector 做了适配。基础提交的 [pd.py](../vllm_metax/models/qwen4_exp/metax/pd.py) 限制了连接器。先关闭 CPU KV Offload，等短请求通过后再核对这项补丁。

```bash
git rev-parse HEAD
git grep -nE 'Qwen4Renderer|Qwen4Tokenizer' -- engine/vllm
git grep -nE 'OffloadingConnector|NixlConnector' -- vllm_metax/models/qwen4_exp/metax
```

如果缺少原生分词器，请先获取匹配版本。只想体验接口时可以[连接现有服务](first-request.md)。

## 在配套环境预览单卡命令

沿用第 02 步的 `MODEL_DIR`。以下 Bash 示例只适用于已审核并信任的模型代码。先预览参数，暂不启用 MTP 和 CPU KV Offload。

```bash
export VLLM_METAX_QSA_INDEX_SHARE=0
export VLLM_METAX_QSA_PREFILL_BLOCK_SHARE=0
args=(
  --model "${MODEL_DIR:?Set MODEL_DIR first}" --port 18000 --
  --served-model-name qwen4-35b-a3b --tensor-parallel-size 1
  --trust-remote-code --tokenizer-mode qwen4
  --dtype bfloat16 --kv-cache-dtype nvfp4
  --mamba-ssm-cache-dtype float16 --enable-mamba-cache-stochastic-rounding
  --block-size 1120 --prefix-match-unit 16 --enable-prefix-caching
  --max-model-len 4480 --max-num-batched-tokens 4480 --max-num-seqs 1
  --gpu-memory-utilization 0.85 --engram-config '{"cpu_offload":true}'
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
)
python tools/kernvane.py serve --dry-run "${args[@]}"
```

预览仅展示拼接后的命令，不能验证引擎支持所有参数。确认端口、模型目录和设备分配后，在同一 Bash 会话启动。

```bash
python tools/kernvane.py serve "${args[@]}"
```

观察日志中的模型加载、缓存分配和图模式。按 [#77](https://github.com/ccf-ai-infra/kernvane/issues/77) 的风险提示，避免在受影响的环境组合使用 `FULL_AND_PIECEWISE` 与异步调度。遇到队列超时或设备不可用立即停止新任务。

## 从短请求走向基线

先在另一终端[验证 API](first-request.md)。若要对齐 #72，再逐项恢复 524288 上下文、32768 批处理 token 上限、32 并发、11 步 MTP 与 Adaptive-K、14 GiB 原生 CPU KV Offload。逐项核对原帖中的开关和图捕获档位。短请求数据不能与 489K 冷启动结果直接比较。

**下一步** · [05 调用 API](first-request.md) · [07 对照基线](benchmark.md)
