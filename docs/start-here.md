# 在一张沐曦 GPU 上运行 Qwen4-35B-A3B

## 认识 Kernvane

假设你要给自己的应用接入 Qwen4。你希望用户发来一份很长的文档时，模型能尽快读完并开始回答。多人同时提问时，你也希望每个人都能持续收到回复。

这两个目标对应推理的两个阶段。**Prefill** 处理输入，长文档会增加这一阶段的工作量。**Decode** 反复生成后续 token，影响回答出现的速度。Kernvane 围绕这两个阶段优化沐曦 GPU 上的推理性能。它把负责调度请求的 vLLM、负责对接沐曦 MACA 平台的后端和执行具体计算的 GPU 算子放在同一份代码里，让开发者能用配套的版本启动服务，再逐项测试优化效果。

已有实验能做到什么？[单卡实验记录 #72](https://github.com/ccf-ai-infra/kernvane/issues/72) 使用一张 64 GiB 的 C550 和特定 INT8 实验权重。一次约 48.9 万 token 的长输入在没有可复用前缀缓存时，约 **29 秒**返回第一个 token。另一组测试中，32 路并发合计峰值生成速度达到 **1,134.2 tokens/s**。前者描述读完长输入后用户要等多久，后者描述整张卡同时服务多路请求的能力。

**这次先让模型回答一个问题。** 我们会检查容器和权重，安装 Kernvane，启动一个只在容器内访问的服务，再从另一个终端发出请求。收到模型生成的文字，就完成了第一次部署。这里用短输入和单并发，方便定位问题。上面的长上下文和并发数据来自独立实验，不能用来判断这次部署是否成功。

## 1. 确认自己在有 GPU 的机器上

准备一张已分配给你的沐曦 GPU。本文以 C550 64 GiB 为参考，其他卡型需要单独验证。使用云平台时，打开算力实例的 Web 终端，或通过 SSH 登录同一个容器。以下命令都在容器里的 Bash 运行。第 1 到 6 步请保持同一个终端打开，后面的命令会用到前面设置的变量。

先查看容器能使用哪张卡、显存还剩多少，以及当前目录能用多少磁盘空间。显存用于运行模型，磁盘用于存放源码、编译产物和权重。

```bash
mx-smi
pwd
df -h .
```

确认能看到分配给你的卡。如果没有设备或显存已被占满，先检查实例和设备分配。选择容器内有足够空间的可写工作目录，后面会在这里新建目录。

接着检查镜像自带的开发工具。Git 用于取代码，Python 用于运行工具，MetaX 版 PyTorch 和 MACA SDK 负责让程序使用 GPU。

```bash
git --version
python --version
python -c 'import torch; print(torch.__version__); print(torch.cuda.device_count())'
command -v cmake_maca
python -m pip show mcoplib
```

本文采用[版本锁定文件](https://github.com/ccf-ai-infra/kernvane/blob/2b0459f/kernvane.lock.json)中的默认构建环境。检查 Python 为 3.11 或 3.12、Torch 为 `2.13.0+metax3.10.1.3`、设备数为 1，并且能找到 `cmake_maca` 和预编译算子包 `mcoplib`。这里的 `torch.cuda` 是该版 PyTorch 暴露的兼容接口。

如果镜像版本不同，先向平台确认是否提供匹配的 MetaX 开发镜像。不要在原镜像中直接升级通用版 Torch。已有其他 SDK 的开发者可查阅[构建说明](https://github.com/ccf-ai-infra/kernvane/blob/2b0459f/docs/developing/kernvane_stack.md)核对可用组合。

## 2. 找到 Qwen4 的权重

代码决定怎样做计算，权重保存模型训练得到的参数。克隆 Kernvane 只会取得代码。启动时还要告诉程序去哪个目录读取模型配置、分词器和权重分片，这个目录就是 **模型路径**。

要对齐 #72，请向模型提供方确认能否取得 `Qwen4-35B-A3B-Apsara-INT8-MTP1207-exp`、对应的启动参数和代码提交。本文没有确认可公开下载的地址。如果平台提供了共享模型，先把它挂载到当前容器，复制容器内的绝对路径。不同 INT8 格式可能需要不同的加载方式。

为什么先确认版本？A3B 表示每个 token 激活约 30 亿参数，模型仍需保存约 350 亿参数。仅按每个参数 2 字节估算，完整 BF16 权重约需 65.2 GiB，还没算运行时缓存。单卡 64 GiB 不能直接照搬全量 BF16 配置。

运行下面的命令，在提示后粘贴实际目录并回车。第一行把路径保存为 `MODEL_DIR`，第二行列出目录内容，最后一条读取配置，不会加载大文件。

```bash
read -r -p 'Qwen4 权重目录的绝对路径 > ' MODEL_DIR
ls -lh -- "$MODEL_DIR"
python - "$MODEL_DIR/config.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    config = json.load(f)
print("模型架构", config.get("architectures"))
print("量化配置", config.get("quantization_config"))
PY
```

目录中应有 `config.json`、分词器文件和权重分片。核对架构与[项目支持的 Qwen4Exp 类型](https://github.com/ccf-ai-infra/kernvane/blob/2b0459f/vllm_metax/models/qwen4_exp/SPEC.md)。如果量化配置为空，先查模型说明，不能只凭目录名判断格式。没有权重时仍可完成第 3、4 步，实际启动前再回到这里。

## 3. 获取配套代码

在第 1 步选好的工作目录执行。先创建一个独立的工作区，避免覆盖已有仓库。然后下载源码，切换到本文核对过的提交，打印版本号。只有第一条打印出新目录后才继续。

```bash
WORK=$(mktemp -d "$PWD/qwen4.XXXXXX") && echo "$WORK"
git clone https://github.com/ccf-ai-infra/kernvane.git "$WORK/kernvane"
cd "$WORK/kernvane"
git switch --detach 2b0459fce1d2876bddb69dce9fae3483df21007a
git rev-parse --short=7 HEAD
```

看到 `2b0459f` 就表示代码版本一致。请记下工作区路径，容器重连时可用它找回源码和环境。这个提交是本文的源码参考点，尚未核实与 #72 的实验提交完全一致。

## 4. 编译并安装 Kernvane

先创建独立的 Python 环境。它能读取镜像已有的 MetaX 软件包，同时将本次新装的依赖放在工作区里。`PY` 保存新环境的 Python 路径，后面始终用它执行命令。

```bash
python tools/kernvane.py env --output "$WORK/env"
PY="$WORK/env/bin/python"
"$PY" tools/kernvane.py deps
"$PY" tools/kernvane.py plan
```

`deps` 安装编译和运行所需的依赖。`plan` 显示接下来要用哪些版本构建软件，便于在耗时的编译前发现版本选错。核对默认运行环境和 `precompiled` 方案。如果提示缺少镜像专用包，先解决缺包问题。

接下来把代码编译为 Python 安装包。输出目录放在仓库外，首次构建时应为空或尚未创建。`--jobs 2` 限制并行编译任务数，降低 CPU 和内存压力。

```bash
"$PY" tools/kernvane.py build --output "$WORK/wheels" --jobs 2
ls "$WORK/wheels"/*.whl
```

确认生成了 vLLM、vLLM MetaX 后端和 Kernvane 算子库三类安装包，再安装到刚建好的环境。这里仅使用本地文件，避免从网络拉取其他版本。最后检查依赖是否完整。

```bash
"$PY" -m pip install --no-index --no-deps "$WORK/wheels"/*.whl
"$PY" -m pip check
```

预期看到 `No broken requirements found.`。如果有冲突，先核对错误中列出的包和镜像版本。

## 5. 启动前，确认服务会加载哪个模型

加载几十 GB 权重可能需要一段时间。先让 Kernvane 把即将交给 vLLM 的命令打印出来，检查是否选对了模型、端口和卡数。这个预览就叫**启动计划**。它不加载权重，也无法检查模型是否兼容或显存是否足够。

下面把启动选项保存在 Bash 数组中，预览和实际启动都使用这一份。这里从短文本请求开始，具体 INT8 权重所需的附加选项仍需与提供方确认。这是一组待实机验证的基础参数。

```bash
server=(--model "${MODEL_DIR:?请先完成第 2 步}" --host 127.0.0.1 --port 18000)
options=(
  --served-model-name qwen4
  --tensor-parallel-size 1
  --language-model-only
  --max-model-len 2048
  --max-num-seqs 1
  --block-size 1024
)
"$PY" tools/kernvane.py serve --dry-run "${server[@]}" -- "${options[@]}"
```

| 设置 | 为什么这样设 |
| --- | --- |
| `--model` 和 `--served-model-name` | 前者是服务器读取的目录，后者是客户端请求时使用的名字 `qwen4`。 |
| `127.0.0.1:18000` | 只接受同一容器内的请求，方便在第二个终端测试。 |
| `--tensor-parallel-size 1` | 一张 GPU 执行模型计算，无需跨卡拆分。 |
| `--language-model-only` | 先验证文本生成，跳过图像等输入。 |
| `--max-model-len 2048` | 单次输入与生成内容合计最多 2048 个 token，先测试短问题。 |
| `--max-num-seqs 1` | 一次处理一条序列，减少首次调试时的变量。 |
| `--block-size 1024` | 沿用仓库基础示例的缓存块大小，每块按 1024 个 token 管理。 |

命令中单独的 `--` 表示后面的选项交给 vLLM。输出中重点看 `vllm_cmd`，找到 `--model` 后的真实目录、端口 `18000` 和并行度 `1`。未选择预设时 `profile` 为 `null`，这是正常的。`env_overrides` 列出启动器额外设置的环境变量。

## 6. 真正启动推理服务

在同一终端复用刚才的参数，去掉 `--dry-run`。现在程序会读取权重、初始化 GPU 和缓存，然后等待请求。

```bash
"$PY" tools/kernvane.py serve "${server[@]}" -- "${options[@]}"
```

观察日志，确认使用了 MetaX 后端。若出现量化格式不支持或模型架构无法识别，记录第一条具体报错，核对权重版本、加载参数和实验提交。若提示显存不足，用 `mx-smi` 检查空闲显存，并确认实际加载的是量化权重。

**服务运行时终端会一直被占用，这是正常现象。** 保持它打开，接下来在同一容器中打开第二个终端。

## 7. 让 Qwen4 回答第一个问题

第二个终端扮演应用客户端。先检查服务是否就绪，再查询服务提供的模型名。这一步可以把连接问题和模型生成问题分开排查。

```bash
curl -i http://127.0.0.1:18000/health
curl -sS http://127.0.0.1:18000/v1/models
```

第一条应返回 HTTP 200，第二条的模型列表应包含 `qwen4`。如果连接被拒绝，先看第一个终端是否仍在加载，确认两个终端属于同一个容器。

现在发送一次文本补全请求。`model` 填第 5 步设置的服务名，`prompt` 是让模型续写的文本，`max_tokens` 限制本次最多生成 64 个 token。

```bash
curl -sS http://127.0.0.1:18000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4",
    "prompt": "问：GPU 为什么适合矩阵乘法？请用一句话回答。\n答：",
    "max_tokens": 64,
    "temperature": 0
  }'
```

在返回的 JSON 中找 `choices[0].text`，这里是模型生成的文字。看到与问题相关的非空回答，就验证了从客户端请求到 GPU 生成再到返回结果的完整流程。若只看到 `error`，请保留错误正文和服务日志。

## 8. 结束测试，保留复现信息

在第一个终端按 **Ctrl+C** 停止服务。等命令提示符恢复后，检查显存是否释放，并记录实际使用的提交号和软件版本。

```bash
mx-smi
git rev-parse HEAD
"$PY" -m pip list | grep -Ei 'torch|vllm|kernvane|mcoplib'
```

把这些信息与镜像版本、权重版本、启动参数和第一次回答一起保存。后续对比 #72 时，还需对齐上下文长度、并发数、缓存和推测解码设置。仅停止推理服务可能仍会产生实例费用，按量租用时请在保存好数据后检查平台的实例状态和计费说明。
