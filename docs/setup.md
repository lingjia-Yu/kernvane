# 02 · 准备环境

[入门目录](../README.md) · [上一页](start-here.md)

先选一条路线。表中列的是实测条件，不能据此推断最低配置。没有权重时可以先体验[已有服务](first-request.md)。

| 条件 | Qwen4 单卡 | Sage 八卡 |
| --- | --- | --- |
| 来源 | [上游实验 #72](https://github.com/ccf-ai-infra/kernvane/issues/72) | [发布版](https://github.com/ccf-ai-infra/kernvane/releases/tag/v0.33.0-kernvane.1) |
| 设备 | 1 × C550，64 GiB，TP1 | 同一节点 8 × C550，TP8 |
| 权重 | Qwen4-35B-A3B-Apsara-INT8-MTP1207-exp | Sage-S2.1-Flash-W8A8 |
| 运行时 | MACA 3.10.3.x，Torch `2.13.0+metax3.10.3.3` | 按发布标签锁定，Torch `2.13.0+metax3.10.1.3` |
| 源码 | 先核对[额外适配](qwen4-start.md)，需要与实验匹配的提交或镜像 | `v0.33.0-kernvane.1`，提交 `f7ccfbb` |

## 检查 Linux 环境

在已分配的 GPU 容器中运行。自建环境需要平台提供驱动、MACA SDK、MetaX Torch 和对应的私有依赖。安装普通 CUDA 版 Torch 会破坏版本匹配。

```bash
mx-smi
python -V
python -c 'import torch; print(torch.__version__, torch.cuda.device_count())'
command -v cmake_maca
df -h /dev/shm
free -h
```

确认设备健康，Torch 的可见卡数符合分配。源码构建使用 Python 3.11 或 3.12。#72 的主机内存为 256 GiB，启用 14 GiB CPU KV Offload 时容器的共享内存为 16 GiB。

## 准备模型

从获授权的模型仓库或平台挂载与上表一致的检查点。将下方路径换成容器内实际目录，在后续步骤沿用同一终端。

```bash
export MODEL_DIR=/path/to/checkpoint
python - <<'PY'
import json, os
from pathlib import Path
p = Path(os.environ["MODEL_DIR"])
c = json.loads((p / "config.json").read_text())
print(c.get("architectures"), c.get("quantization_config"))
for index in p.glob("*.index.json"):
    files = set(json.loads(index.read_text()).get("weight_map", {}).values())
    missing = [f for f in files if not (p/f).is_file()]
    if missing:
        raise SystemExit(f"Missing shards: {missing[:3]}")
PY
```

检查架构、量化配置和分词器文件。脚本只核对索引列出的分片，仍需对照模型来源检查版本与完整性。

**下一步** · [构建与安装](install.md)
