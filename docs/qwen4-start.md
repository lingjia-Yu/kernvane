# 模型开发者 · 试跑 Qwen4-35B-A3B

[返回角色导航](../README.md) · [构建说明](developing/kernvane_stack.md) · [算子开发](kernel-start.md)

目标是在已分配的 C550 环境里完成一次短文本生成。发布版含 [Qwen4 原生算子](../vllm_metax/ops/csrc/c550_qwen4_ops.cu)，下面是待实机验证的起步配置。发布页的 Sage 性能数字不适用于这里。

## 1. 先判断设备能否容纳权重

从你有权使用的模型仓库或平台挂载完整检查点，包括配置、分词器和所有权重分片。请核对模型版本，名称相近的 Qwen3.x 检查点不能替代本次测试。

```bash
export MODEL_DIR=/path/to/Qwen4-35B-A3B
mx-smi
du -sh "$MODEL_DIR"
python - <<'PY'
import json, os, pathlib
p = pathlib.Path(os.environ["MODEL_DIR"])
cfg = json.loads((p / "config.json").read_text())
for key in ("architectures", "model_type", "dtype", "torch_dtype", "quantization_config"):
    print(key, cfg.get(key))
PY
```

- 在[模型注册表](../engine/vllm/model_executor/models/registry.py)核对架构，例如 `Qwen4ExpForCausalLM` 或 `Qwen4ExpForConditionalGeneration`。若不匹配，先核对权重版本与引擎支持情况。
- A3B 表示每个 token 激活的参数量。按 350 亿参数、BF16 每参数 2 字节粗估，仅权重就需要约 65 GiB，另需 KV cache、临时空间和运行时显存。磁盘占用只能辅助判断。
- 下例假设未量化 BF16 权重、单卡可容纳模型。显存不足时先确认可用卡数和模型支持的并行度。量化权重需单独核对格式及后端支持。

## 2. 在匹配的环境构建一次

已有同一提交构建的三个包可跳到第 3 步。否则按[初学者指南](start-here.md)克隆发布标签，进入仓库根目录。使用独立的 Linux MetaX 环境，确认驱动、SDK、镜像提供的 mcoplib 和构建依赖齐全。以下采用默认预编译后端。

```bash
git rev-parse --short=7 HEAD
python -V
python -c 'import torch; print(torch.__version__)'
command -v cmake_maca
```

核对提交前缀 `f7ccfbb`、Python 3.11 或 3.12 和 Torch `2.13.0+metax3.10.1.3`。有缺项时先按[环境指南](developing/kernvane_stack.md)准备镜像及依赖。构建目录须位于仓库外且为空。

```bash
python tools/kernvane.py plan
python tools/kernvane.py build --output ../kernvane-wheels --jobs 2
python -m pip install --no-index --no-deps ../kernvane-wheels/*.whl
python -m pip check
python -m pip show vllm vllm-metax kernvane-kernels
```

检查三包的版本标记与当前提交一致。若提示版本不匹配，先检查 Python 环境和仓库提交。

## 3. 只发一个短请求

在同一终端执行。先用短上下文、单并发确认模型能加载，暂不启用 Sage 专用配置。

```bash
python tools/kernvane.py serve --model "$MODEL_DIR" --port 18000 -- \
  --served-model-name qwen4-local --dtype bfloat16 \
  --max-model-len 2048 --max-num-seqs 1
```

确认日志选中了 MetaX 后端。在第二个终端[检查健康状态并请求生成](first-request.md)。若加载权重时就耗尽显存，缩短输入无法解决权重本身过大的问题。若在分配 KV cache 时失败，检查剩余显存和上下文长度。

记录提交、检查点版本、精度、卡数、峰值显存和首条响应。遇到设备不可用或驱动队列超时，立即停止提交新任务，按[安全指南](developing/metax_c550_kernel_safety.md)处理。
