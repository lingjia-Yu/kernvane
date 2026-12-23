# 在一张沐曦 C550 上部署 Qwen4-35B-A3B：从源码构建到第一条回答

## 认识 Kernvane

假设你要给自己的应用接入 Qwen4。用户发来一份很长的文档时，你希望模型尽快读完并开始回答；多人同时提问时，你希望每个人都能持续收到回复。

这两个目标对应推理的两个阶段。**Prefill** 处理输入，长文档会增加这一阶段的工作量；**Decode** 反复生成后续 token，影响回答出现的速度。Kernvane 围绕这两个阶段优化沐曦 GPU 上的推理性能。它把负责任务调度的 vLLM 引擎、对接沐曦 MACA 平台的后端，以及执行具体计算的 GPU 算子放在同一份代码里，让开发者能用配套版本启动服务，再逐项验证和测量优化效果。

仓库里有三个核心产物，必须来自同一个 commit：

| 包 | 目录 | 作用 |
| --- | --- | --- |
| `vllm` | `engine/` | 推理引擎和 OpenAI 兼容 API 服务 |
| `vllm_metax` | 仓库根目录 | 沐曦后端、模型适配和 C550 算子 |
| `kernvane_kernels` | `packages/kernvane-kernels/` | 独立的 C550 算子包 |

已有实验能做到什么？[单卡实验记录 #72](https://github.com/ccf-ai-infra/kernvane/issues/72) 使用一张 64 GiB 的 C550 和特定 INT8 权重：一次约 48.9 万 token 的冷输入约 **28.99 秒**返回第一个 token，32 路并发下峰值生成速度达到 **1,134.2 tokens/s**。这些数字来自组内 `Issue #72` 的实验环境，是本文的参考基线，**不是本教程环境的实测成绩**。本教程只负责把系统跑到能回答第一个问题；性能测量见文末的[参考基线](#附录-b参考基线issue-72未在本文环境复测)。

**本文目标：在一张 C550 上部署 Qwen4-35B-A3B，并发送第一条推理请求得到回答。** 从源码到回答，中间有几件事要分别验证：Python 能把计算交给 GPU；编译工具能找到沐曦版 PyTorch 和 MACA；Kernvane 能构建并安装；运行时依赖完整；权重格式和模板兼容；最后才是启动服务和发送请求。

### 本次验证环境

| 项目 | 本次环境 |
| --- | --- |
| GPU | 1 × MetaX C550，64 GiB HBM |
| 镜像 Python | 3.12.11（原环境为 Torch 2.10 系列） |
| MACA SDK | 3.9.0.31 |
| 新建 venv Python | 3.12.11 |
| venv PyTorch | `2.13.0+metax3.10.1.3` |
| Kernvane 提交 | `0f80501a10b4a6b3b0026a0b365552d56dc60ed9`（上游 main，2026-12-22） |
| 模型 | `Apsara-Stack/Qwen4-35B-A3B-INT8`（ModelScope，33 个分片，约 79.3 GB） |
| Kernel provider | `precompiled` |

> 本次复现使用上游 main 的 `0f80501`，它包含 `Qwen4Renderer` / `--tokenizer-mode qwen4`（PR #80）以及 Qwen4 混合量化相关修复（PR #79）。更早的 `da11b22` 不含 `Qwen4Renderer`。Kernvane 仍在快速变化，复现时请用 `git rev-parse HEAD` 记录自己的实际提交；命令输出中的版本号、wheel 文件名会随提交变化。
>
> 本文只需要复制标有 `bash` 的命令块。`text`、`json` 输出块和表格用于对照，不需要粘贴进终端。

---

## Phase 1 · 检查设备、源码和权重需求

### 1.1 确认容器里的 GPU 与基础环境

下文命令都在同一个 Linux 容器的 Bash 中执行。如果使用模力方舟，可从实例 Web 终端进入；需要从 Windows 通过 SSH 登录时，参见[容器准备记录](./qwen4-c550-setup.md)。

先确认 GPU、磁盘和镜像自带的 Python，并记录“出厂状态”，以便判断后面哪些变化来自新建的虚拟环境。

```bash
cd /data
mx-smi
df -h /data
python --version
python -c 'import torch; print(torch.__version__, torch.cuda.device_count())'
```

本次预期结果：

```text
0  MetaX C550 ... 860 / 65536 MiB ... Available
Filesystem  Size  Used Avail Use% Mounted on
... /data 约 196G 可用
Python 3.12.11
2.10.0+metax3.9.0.8 1
```

原镜像自带 Torch 2.10、`vllm_metax 0.30.0` 和一批为 Torch 2.10 编译的沐曦私有算子包。后面会创建独立 venv 安装 Torch 2.13，镜像自带的这些包不会在新 venv 中使用。

如果 `mx-smi` 看不到设备，先核对实例分配；后续任何 CMake 参数都无法让容器获得 GPU。

### 1.2 获取最新源码并读取构建计划

新环境可联网时克隆上游仓库；已有源码则确认当前提交和分支。本教程实测的提交是 `0f80501`。

```bash
git clone https://github.com/ccf-ai-infra/kernvane.git /data/kernvane
cd /data/kernvane
git fetch origin
git rev-parse HEAD
git status --short
python tools/kernvane.py plan
```

若要固定到本文使用的提交：

```bash
git checkout 0f80501a10b4a6b3b0026a0b365552d56dc60ed9
```

`plan` 只读取构建锁和检查版本，不安装软件，也不编译。本次 `plan` 输出节选：

```json
{
  "checkout": "0f80501a10b4a6b3b0026a0b365552d56dc60ed9",
  "engine_version": "0.33.0+empty.kernvane.g0f80501a10b4",
  "backend_version_base": "0.33.0+kernvane.g0f80501a10b4.precompiled",
  "provider": "precompiled",
  "runtime": {
    "id": "metax3.10.1.3-torch2.13",
    "status": "validated",
    "torch": "2.13.0+metax3.10.1.3"
  }
}
```

| 计划字段 | 怎样使用 |
| --- | --- |
| `lock.engine.ref = v0.33.0` | 项目基于的 vLLM 版本 |
| `provider = precompiled` | 使用预编译算子方案，仍需构建并安装三个 wheel |
| `lock.build.python = 3.11 / 3.12` | 本次使用 3.12 |
| `runtime.torch = 2.13.0+metax3.10.1.3` | 安装 Torch 时必须保留 `+` 后的完整版本标识 |
| `runtime.status = validated` | 项目登记为已验证组合，仍需在目标容器逐项验证 |

`engine_pristine: false` 表示引擎源码相对上游基线做过项目内修改，这是 Kernvane 的正常状态。工作区是否有未提交修改看 `git status --short`。后面的兼容配置和模型适配目录都放在仓库外，避免改动 Kernvane 源码，构建脚本也更容易通过工作区检查。

### 1.3 为什么必须准备 INT8 权重

`Qwen4-35B-A3B` 名称里的 **A3B** 指每个 token 激活约 30 亿参数，不能按这个数字估算全部权重。我们实测过公开的 BF16 权重目录（`/mnt/moark-models/Qwen4-35B-A3B`，本次集群共享目录）：

- 总计约 **113.6 GB**；
- 其中 MoE experts（BF16）约 **64.4 GB**；
- PLE/ngram embedding 约 **41.0 GB**（可通过 `--engram-config '{"cpu_offload":true}'` 放到 CPU）；
- 即使做 PLE offload，剩余权重仍约 **67.7 GiB**，超过 C550 的 64 GiB 显存，无法单卡放下。

因此单卡部署必须使用 INT8 量化权重。本教程使用队友提供的 ModelScope 版本：

```text
https://www.modelscope.cn/models/Apsara-Stack/Qwen4-35B-A3B-INT8
```

它的 `config.json` 包含 `quantization_config`（`compressed-tensors`，`int-quantized`，W8A8），权重约 **79.3 GB**；配合 PLE CPU offload 后，单卡 GPU 权重约 35–40 GiB。权重在 Phase 4.4 下载，此时不需要提前下载。

如果计划启用 CPU KV Offload，顺便确认 `/dev/shm` 和主机内存。本次容器 `/dev/shm` 为 **16 GiB**，CPU 内存 256 GiB。

```bash
df -h /dev/shm
free -h
```

---

## Phase 2 · 创建独立 PyTorch 环境并验证 GPU 计算

### 2.1 创建虚拟环境并安装沐曦版 PyTorch

镜像原有的 Torch 2.10 不满足 Kernvane 计划要求的 Torch 2.13，因此新建独立 venv。

```bash
python -m venv /data/kernvane-env
source /data/kernvane-env/bin/activate
python -m pip install 'torch==2.13.0+metax3.10.1.3' \
  --index-url https://repos.metax-tech.com/r/maca-pypi/simple
python -m pip install numpy packaging wheel ninja cmake
```

每条命令的作用：

- `python -m venv /data/kernvane-env`：在持久化目录 `/data` 创建隔离环境。
- `source /data/kernvane-env/bin/activate`：激活 venv；提示符会带 `(kernvane-env)`，之后的 `python`/`pip` 指向这个环境，这是后续所有安装和构建的前提。
- `pip install 'torch==2.13.0+metax3.10.1.3'`：从沐曦 PyPI 安装项目锁定的运行时。不要省略 `+metax3.10.1.3`，也不要安装普通 NVIDIA CUDA 版 torch。
- 第二行安装构建工具：NumPy、packaging、wheel、ninja、cmake。本次安装到 CMake 4.5.1，Phase 3 会使用 `cmake_maca` 和 CMake。

> **注意：这个 venv 没有使用 `--system-site-packages`。**
>
> 好处是干净隔离；代价是镜像里为 Torch 2.10 编译的 `mcoplib`、`flash_attn`、`triton` 等私有包在新 venv 中不可见。Phase 4.3 会专门安装与 Torch 2.13 匹配的版本。
>
> 不要用普通 NVIDIA CUDA 版本覆盖这里的 `flash-attn`、`triton` 等包，也不要覆盖已经验证的沐曦版 Torch。

### 2.2 让 GPU 真正完成一次矩阵乘法

先确认 Python 路径和 GPU 计算。`synchronize()` 会等待计算完成，避免只看“提交了任务”就误判成功。

```bash
python - <<'PY'
import sys, torch
print("Python", sys.executable)
print("Torch", torch.__version__)
assert torch.cuda.is_available(), "当前环境看不到 GPU"
print("GPU", torch.cuda.get_device_name(0))
print("Capability", torch.cuda.get_device_capability(0))
print("Arch list", torch.cuda.get_arch_list())
a = torch.randn(1024, 1024, device="cuda")
b = a @ a
torch.cuda.synchronize()
print("Matmul OK", b.shape)
PY
```

预期输出（路径、版本以你的环境为准）：

```text
Python /data/kernvane-env/bin/python
Torch 2.13.0+metax3.10.1.3
GPU MetaX C550
Capability (8, 0)
Arch list ['sm_80']
Matmul OK torch.Size([1024, 1024])
```

记下 `Capability (8, 0)` 和 `Arch list ['sm_80']`。这是沐曦 Torch 兼容层返回的架构信息，Phase 3 会把它填给 `TORCH_CUDA_ARCH_LIST=8.0` 跳过自动探测；它不是沐曦原生编译目标，不要把 `sm_80` 传给 `CUCC_TARGETS`。

导入 torch 时出现 `Could not find flash_attn package installed` 警告是正常的，Phase 4.3 会安装注意力算子包。

### 2.3 重新连接容器后恢复终端环境

如果 SSH 断开后重新连接同一容器，确认 `~/.bashrc` 是否已激活环境并加载 MACA 路径。手动恢复可以使用：

```bash
source /data/kernvane-env/bin/activate
export MACA_PATH=/opt/maca
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib:$LD_LIBRARY_PATH
export PATH=/opt/maca/mxgpu_llvm/bin:/opt/maca/ompi/bin:/opt/maca/ucx/bin:/opt/mxdriver/bin:$PATH
```

`LD_LIBRARY_PATH` 让 Python 和构建产物找到沐曦运行时库（例如 `libmpi.so.40`）；非交互脚本不会自动执行 `~/.bashrc`，所以脚本中也要显式导出。

---

## Phase 3 · 让 CMake 找到沐曦版 PyTorch 和工具链

### 3.1 为什么需要兼容层

Kernvane 构建时通过 `cmake_maca` 调用沐曦 SDK 的 CMake 兼容模块，查找 PyTorch 头文件、库以及 CUDA 风格工具链。直接构建会依次遇到“找不到”的问题：

| 现象 | 原因 | 解决位置 |
| --- | --- | --- |
| 找不到 CUDA Toolkit、`CUDA_NVCC_EXECUTABLE`、`CUDA_INCLUDE_DIRS` | 默认 CMake 模块路径没有沐曦 CUDA 兼容模块 | 把 `$MACA_PATH/tools/cu-bridge/cmake_module/maca` 放到模块搜索路径最前 |
| `CUDA_CUDART_LIBRARY-NOTFOUND` | 沐曦把 CUDA runtime 映射到 `libmcruntime.so` | 显式补 `CUDA_cudart_LIBRARY` |
| `CUDAToolkit_VERSION` 缺失 | Torch 自带 `FindCUDAToolkit.cmake` 会另做版本探测 | 指定兼容版本 `11.6.0`（当前环境临时做法） |
| `Unknown CMake command "cuda_select_nvcc_arch_flags"` | Torch 需要这个函数但默认未加载 | 显式 `include` `FindCUDA/select_compute_arch.cmake` |
| `CUDA_DETECT_INSTALLED_GPUS` 的 `try_run` 失败 | 本环境自动探测 GPU 架构不可用 | 设置 `TORCH_CUDA_ARCH_LIST=8.0` 跳过探测 |
| `CUDA_nvrtc_LIBRARY-NOTFOUND` | 本环境没有独立 `libnvrtc` | 按 SDK `tools/cu-bridge/tools/link.json` 映射到 `libmcruntime.so` |
| `CUDA::cudart` target 不存在 | Torch 的 CMake 目标需要该导入库 | 通过库变量和兼容模块补齐链接目标 |

为了不修改 Kernvane 源码，也不改动 `/opt/maca` 系统 SDK，在仓库外创建两个兼容文件：`maca.cmake` 和包装脚本 `cmake_maca`。这是本次环境成功构建所用的配置。

> 手动指定的 `11.6.0` 版本和库映射属于**当前环境的兼容性处理**，不是适用于所有 MACA 环境的官方方案。换容器、换 SDK 或换 Torch 后需要重新核对。

### 3.2 设置构建路径并确认工具存在

```bash
source /data/kernvane-env/bin/activate
export MACA_PATH=/opt/maca
export CUDA_HOME=$MACA_PATH/tools/cu-bridge
export CUDA_PATH=$CUDA_HOME
export CUDA_BIN_PATH=$CUDA_HOME
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib:$LD_LIBRARY_PATH
export PATH=/data/kernvane-cmake-fix/bin:$CUDA_HOME/bin:$CUDA_HOME/tools:$PATH
export TORCH_CUDA_ARCH_LIST=8.0
command -v cmake_maca
command -v nvcc
nvcc --version
cmake --version
```

`MACA_PATH` 指向 SDK；`CUDA_HOME` 指向 cu-bridge（它提供 CUDA 风格入口，实际编译器由沐曦提供）；`PATH` 把仓库外的 `cmake_maca` 包装脚本放到最前，这是 Phase 4 构建时使用兼容层的关键。

本次 `nvcc` 位于 `/opt/maca/tools/cu-bridge/bin/nvcc`，输出 `mxcc version 1.0.0`。`cmake_maca` 实际选择容器生成的 `cucc`，路径无需照抄。

确认 SDK 的库映射和文件存在：

```bash
grep -n 'set(CUDA_CUDART_LIBRARY ' "$CUDA_HOME/cmake_module/maca/FindCUDA.cmake"
ls -l "$MACA_PATH/lib/libmcruntime.so" "$CUDA_HOME/include/cuda_runtime.h" \
      "$CUDA_HOME/tools/link.json"
```

第一条应看到 SDK 把 `CUDA_CUDART_LIBRARY` 指向 `/opt/maca/lib/libmcruntime.so`。找不到独立的 `libcudart.so` 是正常的，不要创建系统软链接。

### 3.3 创建兼容 CMake 配置

下面的命令写入 `/data/kernvane-cmake-fix/maca.cmake`。正式构建时会通过 `CMAKE_PROJECT_vllm_extensions_INCLUDE` 自动加载它。

```bash
mkdir -p /data/kernvane-cmake-fix/bin
cat > /data/kernvane-cmake-fix/maca.cmake <<'EOF'
list(PREPEND CMAKE_MODULE_PATH
    "$ENV{MACA_PATH}/tools/cu-bridge/cmake_module/maca"
)

include("$ENV{MACA_PATH}/tools/cu-bridge/cmake_module/maca/FindCUDA/select_compute_arch.cmake")

set(CUDA_cudart_LIBRARY
    "$ENV{MACA_PATH}/lib/libmcruntime.so"
    CACHE FILEPATH "MACA CUDA Runtime" FORCE)

set(CUDA_nvrtc_LIBRARY
    "$ENV{MACA_PATH}/lib/libmcruntime.so"
    CACHE FILEPATH "MACA NVRTC" FORCE)

set(CUDA_cuda_driver_LIBRARY
    "$ENV{MACA_PATH}/tools/cu-bridge/lib/libcuda.so"
    CACHE FILEPATH "MACA CUDA Driver" FORCE)

message(STATUS "Kernvane MACA compatibility configuration v6 loaded")
EOF
```

各项作用：

- `list(PREPEND CMAKE_MODULE_PATH ...)`：优先搜索沐曦 SDK 的 `cmake_module/maca`，找到沐曦定制的 `FindCUDA.cmake`。
- `include(.../select_compute_arch.cmake)`：补上 Torch 需要的 `cuda_select_nvcc_arch_flags`。
- `CUDA_cudart_LIBRARY`：CUDA runtime 映射到 `/opt/maca/lib/libmcruntime.so`。
- `CUDA_nvrtc_LIBRARY`：无独立 NVRTC，按 `link.json` 映射指向 `libmcruntime.so`。
- `CUDA_cuda_driver_LIBRARY`：驱动库指向 cu-bridge 的 `libcuda.so`。

### 3.4 创建 `cmake_maca` 包装脚本

Kernvane 的 `setup.py` 会强制传入 `-DCMAKE_CUDA_COMPILER=...`，本环境需要让 `cmake_maca` 自己选择 `cucc`。包装脚本过滤该参数，并为非查询类 CMake 调用追加兼容变量和注入上面的 `maca.cmake`。

```bash
cat > /data/kernvane-cmake-fix/bin/cmake_maca <<'EOF'
#!/bin/bash

REAL_CMAKE=/opt/maca/tools/cu-bridge/tools/cmake_maca

for arg in "$@"; do
    case "$arg" in
        --version|--build|--install|--help*|-E|-P)
            exec "$REAL_CMAKE" "$@"
            ;;
    esac
done

args=()

for arg in "$@"; do
    case "$arg" in
        -DCMAKE_CUDA_COMPILER=*)
            continue
            ;;
        *)
            args+=("$arg")
            ;;
    esac
done

exec "$REAL_CMAKE" "${args[@]}" \
    -DCMAKE_PROJECT_vllm_extensions_INCLUDE=/data/kernvane-cmake-fix/maca.cmake \
    -DCUDA_CUDART=/opt/maca/lib/libmcruntime.so \
    -DCMAKE_CUDA_COMPILER_TOOLKIT_VERSION=11.6.0 \
    -DCMAKE_CUDA_COMPILER_VERSION=11.6.0 \
    -DCUDAToolkit_VERSION=11.6.0 \
    -DTORCH_CUDA_ARCH_LIST=8.0
EOF
chmod +x /data/kernvane-cmake-fix/bin/cmake_maca
```

追加参数说明：

| 参数 | 作用 |
| --- | --- |
| `CMAKE_PROJECT_vllm_extensions_INCLUDE` | 在 Kernvane 的 `vllm_extensions` 工程解析开始时加载 `maca.cmake` |
| `CUDA_CUDART` | Torch 自带 `FindCUDAToolkit.cmake` 查询这个变量；SDK 设置的 `CUDA_CUDART_LIBRARY` 是另一个变量 |
| 三个 `11.6.0` | 绕过版本探测失败；实际 MACA 版本是 `3.9.0.31`，这里填兼容探测值 |
| `TORCH_CUDA_ARCH_LIST=8.0` | 来自 Phase 2 的兼容架构，跳过 `try_run` |

确认 `PATH` 中最先找到包装脚本而不是 SDK 自带工具：

```bash
which cmake_maca
```

预期输出：

```text
/data/kernvane-cmake-fix/bin/cmake_maca
```

如果显示 `/opt/maca/...` 下的路径，检查 3.2 的 `export PATH=/data/kernvane-cmake-fix/bin:...` 是否在当前终端生效。

---

## Phase 4 · 构建 Kernvane、安装依赖并准备 Qwen4 权重

### 4.1 构建三个 wheel

`kernvane.py build` 会把当前提交导出到临时目录构建，不会修改工作区。三个产物必须来自同一个提交。输出目录要在仓库外且为空的新目录；每次改配置或重建都换新目录，避免旧 CMake 缓存干扰。

```bash
cd /data/kernvane

set -o pipefail
python tools/kernvane.py build \
    --output /data/kernvane-wheels-v7 \
    --jobs 2 2>&1 | tee /data/kernvane-build-v7.log
echo "Build exit code: $?"
```

- `set -o pipefail`：管道中构建失败时也能拿到非零退出码，否则 `tee` 成功会掩盖失败。
- `--output ...`：wheel 输出目录，必须在仓库外且未使用过。
- `--jobs 2`：限制并行编译任务数，降低内存压力。
- `tee`：同时输出到屏幕并保存日志，便于定位第一条 `CMake Error` / `FAILED:`。

构建成功时退出码为 `0`，并看到：

```text
Successfully built vllm
Successfully built vllm_metax
Successfully built kernvane-kernels
```

检查产物：

```bash
ls -lh /data/kernvane-wheels-v7
cat /data/kernvane-wheels-v7/build.json
```

本次应生成三个 wheel 和一个 `build.json`：

```text
vllm-0.33.0+empty.kernvane.g0f80501a10b4-cp312-cp312-linux_x86_64.whl
vllm_metax-0.33.0+kernvane.g0f80501a10b4.precompiled.maca3.9.0.31.torch2.13.0-cp312-cp312-linux_x86_64.whl
kernvane_kernels-0.1.0+kernvane.g0f80501a10b4-py3-none-any.whl
build.json
```

`build.json` 记录本次构建的 commit、provider、Torch 运行时、MACA 版本、架构和每个 wheel 的 SHA-256：

```json
{
  "checkout": "0f80501a10b4a6b3b0026a0b365552d56dc60ed9",
  "provider": "precompiled",
  "runtime": { "id": "metax3.10.1.3-torch2.13", "torch": "2.13.0+metax3.10.1.3" },
  "environment": { "maca": "3.9.0.31", "arch": "xcore1002", "jobs": 2 }
}
```

构建失败时先看日志里的第一条 `CMake Error` 或 `FAILED:`，不要只看最后一条。如果报的是 Phase 3 处理过的工具链错误，确认 `which cmake_maca` 指向包装脚本、环境变量已经导出，并换一个新的空输出目录重试。

### 4.2 安装三个 wheel

```bash
source /data/kernvane-env/bin/activate
python -m pip install --no-index --no-deps /data/kernvane-wheels-v7/*.whl
```

`--no-index --no-deps` 表示只安装本地 wheel 本身，不从网络解析依赖；运行时依赖在 4.3 单独处理。预期看到：

```text
Successfully installed kernvane-kernels-0.1.0+kernvane.g0f80501a10b4 \
  vllm-0.33.0+empty.kernvane.g0f80501a10b4 \
  vllm-metax-0.33.0+kernvane.g0f80501a10b4.precompiled.maca3.9.0.31.torch2.13.0
```

查看已安装版本：

```bash
python -m pip list | grep -Ei "vllm|kernvane|mcoplib|torch|triton|flash|transformers"
```

此时只有三个 Kernvane 包和 `torch`，`pip check` 会报大量缺失，这是下一步要补齐的工作。

### 4.3 安装运行时依赖

依赖分两部分：先装与 Torch 2.13 匹配的沐曦私有算子包，再用项目自带命令装公共 Python 依赖。

#### 4.3.1 安装 Torch 2.13 对应的沐曦私有 wheel

`requirements/maca_private.txt` 列出了 `validated` 运行时的私有包，来源是沐曦 PyPI。其中两项在当前索引上无法匹配：

- `deep_gemm==0.5.0+maca3.10.1.0`：索引上没有该版本（只有 `1.0.0` 或 Torch 2.10/2.8/2.4 的构建）。
- `deep_ep==1.0.0+metax3.9.0.11torch2.10`：只有 Torch 2.10 等构建，没有 Torch 2.13 版本。

先过滤这两行生成临时清单，再用 `--no-deps` 安装其余私有包。`--no-deps` 很重要：这些包的 Python 依赖统一交给 4.3.2 的 `kernvane.py deps` 处理，否则解析器会被版本约束卡住。

```bash
cd /data/kernvane
grep -vE '^(deep_gemm|deep_ep)==' requirements/maca_private.txt \
  > /data/kernvane-private-torch213.txt

python -m pip install --no-deps -r /data/kernvane-private-torch213.txt \
  --extra-index-url https://repos.metax-tech.com/r/maca-pypi/simple \
  --trusted-host repos.metax-tech.com
```

这一步会下载数 GB 的算子 wheel（`flash_attn`、`triton`、`flashinfer`、`mamba_ssm` 等），网络慢时需要几分钟到十几分钟；`torch` 已满足会被跳过。完成后核对关键包：

```bash
python -m pip list | grep -Ei "mcoplib|triton|flash|apex|mamba|mctlass|tile|maca"
```

本次安装到的版本节选：

```text
mcoplib              0.4.16+g5610668.maca3.10.0.27.torch2.13
triton               3.6.0+metax3.10.1.3torch2.13
flash_attn           2.6.3+metax3.10.1.3torch2.13
flash_attn_3         3.0.0+metax3.10.1.3torch2.13
flash_mla            1.0.1+metax3.10.1.3torch2.13
flashinfer           0.2.6+metax3.10.1.3torch2.13
mamba_ssm            2.2.4+metax3.10.1.3torch2.13
mctlassEx            0.1.1+metax3.10.1.3torch2.13
maca-tile            1.3.0+metax3.10.1.3torch2.13
tilelang             0.1.13+maca
apache-tvm-ffi       0.1.11+maca
```

> **MACA 版本提示。** 当前容器 SDK 是 `3.9.0.31`，Torch 是 `metax3.10.1.3`，索引上 Torch 2.13 的 `mcoplib` 是 `maca3.10.0.27` 构建。导入 `mcoplib` 会打印：
>
> ```text
> WARNING: Release maca version incompatibility, building env maca=3.10, building env maca=3.9.
> INFO: MACA minimum compatibility check passed: 3.9.0 >= 3.8.2.
> ```
>
> 最低兼容检查通过且 `mcoplib._C`、`mcoplib._moe_C` 可以导入，本次单卡部署与第一条请求均正常。这是需要重点观察的风险；如果出现算子或符号错误，先回来核对 SDK 与私有包版本。

#### 4.3.2 安装公共运行时依赖

`kernvane.py deps` 读取项目生成的公共依赖清单，并用当前环境已安装的私有包版本作为约束（constraints）进行安装，不改动 `requirements/` 文件。使用 precompiled provider 时它必须先能看到 `mcoplib`，所以顺序是先 4.3.1 再本步。

```bash
cd /data/kernvane
python tools/kernvane.py deps --provider precompiled
```

网络慢时建议放后台并记录日志，避免终端断开看不到进度：

```bash
setsid nohup bash -c '
  source /data/kernvane-env/bin/activate
  cd /data/kernvane
  python tools/kernvane.py deps --provider precompiled
' > /data/kernvane-deps.log 2>&1 < /dev/null &
tail -f /data/kernvane-deps.log
```

它会安装 `transformers`（本次 5.20.2）、`tokenizers`、`fastapi`、`aiohttp`、`compressed-tensors`、`xgrammar`、`openai`、`pydantic`、`safetensors` 等。日志末尾应出现 `Successfully installed ...`。如果报告 `deep_ep`/`deep_gemm` 为 validation gaps，是 4.3.1 已说明的缺口。

#### 4.3.3 补齐几个小依赖

```bash
python -m pip install pybind11 msgpack ml-dtypes 'z3-solver>=4.13.0,<4.15.5'
```

- `pybind11`：`mcoplib` 的依赖。
- `msgpack`：`mooncake-transfer-engine` 的依赖。
- `ml-dtypes`、`z3-solver`：`tilelang` 的依赖，版本必须满足 `tilelang` 的约束。

#### 4.3.4 检查导入与依赖状态

先确认库路径在当前 shell 生效：

```bash
export MACA_PATH=/opt/maca
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib:$LD_LIBRARY_PATH
export PATH=/opt/maca/mxgpu_llvm/bin:/opt/maca/ompi/bin:/opt/maca/ucx/bin:/opt/mxdriver/bin:$PATH
source /data/kernvane-env/bin/activate
```

逐个模块做导入测试，避免一个模块的问题阻塞其他模块的判断：

```bash
for m in torch triton mcoplib flash_attn flash_attn_3 flash_mla flashinfer \
         transformers compressed_tensors vllm_metax kernvane_kernels vllm; do
  echo ">>> $m"
  timeout 40 python -c "import $m; print('OK', getattr($m, '__version__', ''))" 2>&1 | tail -3
  echo "rc=$?"
done
```

所有模块都应输出 `OK` 且 `rc=0`。`mcoplib` 还会打印版本和兼容性检查信息，确认输出 `MACA minimum compatibility check passed`。

然后检查依赖：

```bash
python -m pip check
```

本次仍有以下已知告警：

```text
vllm-metax ... requires deep-ep, which is not installed.
vllm-metax ... requires deep-gemm, which is not installed.
lmcache ... requires aiofile, which is not installed.
... (lmcache 的其他可选依赖与版本上限冲突)
```

- `deep_ep`、`deep_gemm`：当前沐曦索引没有 Torch 2.13 版本，暂缺；本次单卡部署和第一条请求未受影响。
- `lmcache` 告警：它属于 KV cache / PD 分离连接器，带较多可选依赖和版本上限；本次单卡不启用 lmcache，启动和请求均正常。若启用相关功能再按报错补齐。

如果导入时报 `libmpi.so.40: cannot open shared object file`，通常是当前 shell 没设置 `LD_LIBRARY_PATH`，回到前面导出的步骤即可。

### 4.4 下载 Qwen4-35B-A3B INT8 权重

权重放在 `/data/models/Qwen4-35B-A3B-INT8`。总大小约 79 GB（33 个 safetensors 分片），确保 `/data` 剩余空间足够。

下面的脚本与本次实际下载一致：从 ModelScope 文件 API 获取文件列表，用 `curl` 并发下载；已存在文件跳过，`.part` 断点续传，网络中断后重复执行即可继续。

```bash
mkdir -p /data/models/Qwen4-35B-A3B-INT8
cat > /data/download_apsara.sh <<'EOS'
#!/bin/bash
set -u
DEST=/data/models/Qwen4-35B-A3B-INT8
BASE='https://www.modelscope.cn/models/Apsara-Stack/Qwen4-35B-A3B-INT8/resolve/master'
LIST=/data/apsara_paths.txt
python3 - <<'PY'
import json, urllib.request
api='https://www.modelscope.cn/api/v1/models/Apsara-Stack/Qwen4-35B-A3B-INT8/repo/files?Revision=master&Recursive=true'
d=json.load(urllib.request.urlopen(api, timeout=60))['Data']['Files']
open('/data/apsara_paths.txt','w').write('\n'.join(f['Path'] for f in d if f.get('Type')=='blob')+'\n')
PY
export DEST BASE
cat "$LIST" | xargs -P 6 -I{} bash -c '
  p="$1"; dest="$DEST/$p"
  if [ -s "$dest" ]; then echo "SKIP $p"; exit 0; fi
  mkdir -p "$(dirname "$dest")"
  echo "START $p"
  curl -sSL --retry 5 --retry-delay 5 -C - -o "$dest.part" "$BASE/$p" \
    && mv "$dest.part" "$dest" && echo "DONE $p $(stat -c%s "$dest")" || echo "FAIL $p"
' _ {}
echo "ALL_DONE"
EOS
chmod +x /data/download_apsara.sh
setsid nohup /data/download_apsara.sh > /data/download_apsara.log 2>&1 < /dev/null &
tail -f /data/download_apsara.log
```

下载过程中如果出现 `FAIL ...`, 等待脚本结束后再执行一次 `/data/download_apsara.sh`，它会跳过已完成文件并继续未完成分片。下载完成后检查文件完整性和分片数量：

```bash
python3 - <<'PY'
import json, os, struct
D='/data/models/Qwen4-35B-A3B-INT8'
idx=json.load(open(D+'/model.safetensors.index.json'))
wm=idx['weight_map']
files=sorted(set(wm.values()))
bad=[]
for f in files:
    p=os.path.join(D,f)
    with open(p,'rb') as fh:
        n=struct.unpack('<Q', fh.read(8))[0]
        h=json.loads(fh.read(n))
    missing=[k for k in wm if wm[k]==f and k not in h]
    if missing:
        bad.append((f, missing[:2]))
print('shards', len(files), 'bad', bad[:5], 'tensors', len(wm),
      'total_GB', round(idx['metadata']['total_size']/1e9, 3))
PY
```

本次预期结果：

```text
shards 33 bad [] tensors 64617 total_GB 79.325
```

同时确认没有残留 `.part` 文件：

```bash
ls /data/models/Qwen4-35B-A3B-INT8/*.part 2>/dev/null || echo "no partial files"
```

### 4.5 让当前 Kernvane 识别这份权重（本地适配）

下载后的 `config.json` 使用公开 Qwen4 命名：

```text
architectures: ["Qwen4MoeForConditionalGeneration"]
model_type: "qwen4_moe"
text_config.model_type: "qwen4_moe_text"
```

而当前环境 transformers 5.20.2 只注册了 `qwen4_exp` / `qwen4_exp_text` / `qwen4_exp_vision`，直接加载会报：

```text
Error parsing config for ...: The checkpoint you are trying to load has model type
`qwen4_moe` but Transformers does not recognize this architecture.
```

Kernvane 当前 Qwen4 路径注册的架构是 `Qwen4ExpForConditionalGeneration`。在不修改原始权重和原始目录的前提下，创建一个软链接适配目录，只改写 `config.json`：

```bash
SRC=/data/models/Qwen4-35B-A3B-INT8
DST=/data/models/Qwen4-35B-A3B-INT8-exp
rm -rf "$DST"
mkdir -p "$DST"
for f in "$SRC"/*; do
  b=$(basename "$f")
  if [[ "$b" == *.safetensors ]]; then
    ln -s "$f" "$DST/$b"
  elif [ -d "$f" ]; then
    cp -r "$f" "$DST/$b"
  elif [ "$b" != "config.json" ]; then
    cp "$f" "$DST/$b"
  fi
done
python3 - <<'PY'
import json
c = json.load(open('/data/models/Qwen4-35B-A3B-INT8/config.json'))
c['architectures'] = ['Qwen4ExpForConditionalGeneration']
c['model_type'] = 'qwen4_exp'
c['text_config']['model_type'] = 'qwen4_exp_text'
c['vision_config']['model_type'] = 'qwen4_exp_vision'
json.dump(c, open('/data/models/Qwen4-35B-A3B-INT8-exp/config.json', 'w'), indent=2)
PY
```

验证配置可以被 Kernvane 识别，并且 tokenizer mode 自动选择 `qwen4`：

```bash
cd /data/kernvane
python - <<'PY'
from vllm.config import ModelConfig
mc = ModelConfig(
    model="/data/models/Qwen4-35B-A3B-INT8-exp",
    trust_remote_code=True,
    dtype="bfloat16",
    max_model_len=4480,
)
print("arch:", mc.architectures)
print("model_type:", mc.hf_config.model_type)
print("tokenizer_mode:", mc.tokenizer_mode)
print("quant:", mc.quantization)
PY
```

本次预期输出：

```text
arch: ['Qwen4ExpForConditionalGeneration']
model_type: qwen4_exp
tokenizer_mode: qwen4
quant: compressed-tensors
```

> 这个 `model_type` 改写只是当前版本（transformers 5.20.2 + Kernvane `0f80501`）的兼容做法。以后 Kernvane 或 transformers 原生支持 `qwen4_moe` 后，应优先使用官方配置方式，不要盲目继续使用这个适配目录。

### Phase 4 验收

- `/data/kernvane` 位于 `0f80501`（或你记录的提交），源码未被修改。
- 构建兼容层位于 `/data/kernvane-cmake-fix/`。
- 三个 wheel 位于 `/data/kernvane-wheels-v7/`，日志为 `/data/kernvane-build-v7.log`。
- `/data/kernvane-env` 中安装了三个 Kernvane wheel、Torch `2.13.0+metax3.10.1.3`、匹配 torch 2.13 的沐曦私有算子包和公共运行时依赖。
- `python -m pip check` 只剩 `deep_ep`、`deep_gemm` 和 `lmcache` 相关告警。
- 权重在 `/data/models/Qwen4-35B-A3B-INT8`，适配目录在 `/data/models/Qwen4-35B-A3B-INT8-exp`。
- 原镜像的 Torch 2.10 环境、`/opt/maca` SDK 未改动。

---

## Phase 5 · 启动单卡 Qwen4 服务

先启动一个资源占用较小、最容易验证的配置：长度 4480、单并发、不启用 CPU KV Offload 和 MTP。第一条请求验证通过后，再决定是否启用完整的 Issue #72 基线配置。

### 5.1 准备启动脚本

`kernvane.py serve` 自己的参数（`--model`、`--port` 等）放在 `--` 前，其余 vLLM 引擎参数放在 `--` 后。启动脚本还会显式导出库路径和运行环境。

```bash
cat > /data/start_qwen4.sh <<'EOS'
#!/bin/bash
set -u
source /data/kernvane-env/bin/activate
export MACA_PATH=/opt/maca
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib:${LD_LIBRARY_PATH:-}
export PATH=/opt/maca/mxgpu_llvm/bin:/opt/maca/ompi/bin:/opt/maca/ucx/bin:/opt/mxdriver/bin:$PATH
export HF_HOME=/data/huggingface_home
export HF_HUB_CACHE=$HF_HOME/hub
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_METAX_QSA_INDEX_SHARE=0
cd /data/kernvane
exec python tools/kernvane.py serve \
  --model /data/models/Qwen4-35B-A3B-INT8-exp \
  --port 18000 -- \
  --served-model-name qwen4-35b-a3b \
  --tensor-parallel-size 1 \
  --trust-remote-code \
  --dtype bfloat16 --kv-cache-dtype nvfp4 \
  --mamba-ssm-cache-dtype float16 --enable-mamba-cache-stochastic-rounding \
  --block-size 1120 --prefix-match-unit 16 --enable-prefix-caching \
  --max-model-len 4480 --max-num-batched-tokens 4480 --max-num-seqs 1 \
  --gpu-memory-utilization 0.85 --engram-config '{"cpu_offload":true}' \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
EOS
chmod +x /data/start_qwen4.sh
```

主要参数的作用：

| 参数 | 作用 |
| --- | --- |
| `--served-model-name qwen4-35b-a3b` | API 请求里使用的模型名 |
| `--tensor-parallel-size 1` | 单卡部署，不做张量并行 |
| `--trust-remote-code` | 加载模型目录中的 Qwen4 tokenizer/处理代码；只应对可信模型目录使用 |
| `--dtype bfloat16` | 计算精度；INT8 权重由 `quantization_config` 控制，不是把普通权重转成 INT8 |
| `--kv-cache-dtype nvfp4` | C550 上的 KV cache 量化格式，减少显存占用 |
| `--mamba-ssm-cache-dtype float16` + `--enable-mamba-cache-stochastic-rounding` | Qwen4 混合 GDN/Mamba 缓存与随机舍入设置 |
| `--block-size 1120`、`--prefix-match-unit 16`、`--enable-prefix-caching` | KV block 与前缀缓存对齐设置 |
| `--max-model-len 4480`、`--max-num-batched-tokens 4480`、`--max-num-seqs 1` | 先限制上下文长度、批处理和并发，降低显存与验证难度 |
| `--gpu-memory-utilization 0.85` | 允许 vLLM 使用的 GPU 显存比例 |
| `--engram-config '{"cpu_offload":true}'` | 把 PLE/ngram embedding 放到 CPU，避免单卡权重放不下（必须有足够主机内存） |
| `--tool-call-parser qwen3_coder --reasoning-parser qwen3` | 解析 Qwen 系列工具调用和思考字段 |
| `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'` | 只对 decode 启用 CUDA Graph |

### 5.2 启动并观察日志

```bash
setsid nohup /data/start_qwen4.sh > /data/qwen4-serve.log 2>&1 < /dev/null &
echo "serve pid=$!"
tail -f /data/qwen4-serve.log
```

启动过程的关键里程碑（路径、时间以实际环境为准）：

```text
Version info: mcoplib_Version = '0.4.16' ...
INFO: Torch version compatibility check passed ...
Resolved architecture: Qwen4ExpForConditionalGeneration
Defaulting to tokenizer_mode='qwen4' for Qwen4ExpForConditionalGeneration
Using max model len 4480
...
Loading safetensors checkpoint shards: 100% Completed | 33/33
Model loading took 35.41 GiB memory and 167.1 seconds
Available KV cache memory: 16.24 GiB
GPU KV cache size: 601,027 tokens
...
INFO:     Application startup complete.
```

首次运行需要较长时间：

- 加载 33 个分片（本次模型加载约 167 秒）；
- 运行时可能首次用 `mxcc` 编译 C550 扩展（`c550_qwen4_ops`、`c550_gdn_prefill_ops` 等），编译缓存在 `/tmp/kernvane_c550_ext`；
- CUDA Graph capture 也要几十秒到几分钟。首次总耗时可能超过 10 分钟，不要因为日志一段时间没有新输出就误判卡死；可以查看 `ps` 中 `EngineCore` 的 CPU 占用和 `mx-smi` 显存变化确认仍在工作。

### 5.3 检查服务和模型名

```bash
curl -sS -m 10 -w '\nhttp=%{http_code}\n' http://127.0.0.1:18000/health
curl -sS -m 10 http://127.0.0.1:18000/v1/models
```

预期：

```text
http=200
{"object":"list","data":[{"id":"qwen4-35b-a3b","object":"model",...}]}
```

`/v1/models` 返回的 `id` 就是后面请求中要填的 `model` 名称。

### 5.4 可选：启用 Issue #72 的完整基线配置

如果要在同一张卡上对齐 Issue #72 的长上下文、14 GiB CPU KV Offload、MTP 和 32 并发配置，需要使用另一组启动参数，并且要处理一个当前代码的校验限制。完整配置本次仅验证到服务启动与 `/health` 返回 200，**没有在完整配置上重新做第一条推理请求或性能复测**。

完整配置关键参数：

```text
--tokenizer-mode qwen4
--kv-offloading-backend native --kv-offloading-size 14
--max-model-len 524288 --max-num-batched-tokens 32768 --max-num-seqs 32
--async-scheduling
--speculative-config '{"method":"mtp","num_speculative_tokens":11,"num_speculative_tokens_per_batch_size":[[1,8,11],[9,16,4],[17,32,3]],"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"int8"}'
--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
```

环境变量至少设置当前 main 支持的：

```bash
export VLLM_METAX_QSA_INDEX_SHARE=0
export VLLM_METAX_ADAPTIVE_K=1
```

> Issue #72 提到的一些细粒度环境变量（例如 `VLLM_METAX_QSA_SPARSE_HM_NVFP4_C550`、`VLLM_METAX_GDN_F2_C550_V4` 等）在当前 main 的 `vllm_metax/envs.py` 中已经不存在或改名，设置后会打印 `Unknown vLLM environment variable detected`。请以当前版本源码里的变量名为准。
>
> 启用 14 GiB CPU KV Offload 前确认 `/dev/shm` 有足够空间（本次为 16 GiB）。

**OffloadingConnector 校验补丁。** 启用 `--kv-offloading-backend native` 后，后续启动会报：

```text
ValueError: Qwen4Exp PD currently requires the native NixlConnector.
```

Issue #72 的说明是：`vllm_metax/models/qwen4_exp/metax/pd.py` 的 `validate_pd_config()` 和 `qsa.py` 的 `supports_kv_connector()` 把所有非空 KV connector 都视作 P/D 分离，只允许 `NixlConnector`，需要放行本地 `OffloadingConnector`。最小修改如下（属于当前版本本地适配，不是官方通用方案）：

`vllm_metax/models/qwen4_exp/metax/pd.py`：

```python
    transfer = vllm_config.kv_transfer_config
    if transfer is None or transfer.kv_connector is None:
        return
    if (
        transfer.kv_connector == "OffloadingConnector"
        and not transfer.kv_connector_module_path
    ):
        return
    if not supports_nixl_transfer(vllm_config):
        raise ValueError("Qwen4Exp PD currently requires the native NixlConnector.")
```

`vllm_metax/models/qwen4_exp/metax/qsa.py` 的 `supports_kv_connector()`：

```python
        if supports_nixl_transfer(config):
            return True
        transfer = config.kv_transfer_config
        return (
            transfer is not None
            and transfer.kv_connector == "OffloadingConnector"
            and not transfer.kv_connector_module_path
        )
```

修改源码后重新构建并安装 wheel，或本地验证时同时改 `/data/kernvane-env/lib/python3.12/site-packages/vllm_metax/models/qwen4_exp/metax/{pd.py,qsa.py}` 中对应文件。之后重新启动即可。

本次完整配置启动成功后观察到的关键日志：

```text
Model loading took 39.66 GiB memory and 52.0 seconds
Graph capturing finished in 163 secs, took 0.78 GiB
Available KV cache memory: 7.66 GiB
GPU KV cache size: 913,329 tokens, Maximum concurrency for 524,288 tokens per request: 1.74x
Creating v1 connector with name: OffloadingConnector ...
Creating offloading spec with name: CPUOffloadingSpec
Created mmap file /dev/shm/vllm_offload_....mmap (15.03 GB)
Unlinked mmap file /dev/shm/vllm_offload_....mmap
INFO:     Application startup complete.
```

完整配置本次启动到健康检查通过约 10 分钟。由于没有指定 #72 的 48 档 CUDAGraph sizes，默认 graph capture 档位更多，KV tokens 数（913,329）与 #72 的 1,135,594 有差异；这是配置差异，不代表权重或服务异常。

---

## Phase 6 · 发送第一条推理请求并验证回答

以下操作在 Phase 5.1 的简化配置上完成并已验证成功。服务运行在 `127.0.0.1:18000`。

### 6.1 用 curl 调用 `/v1/chat/completions`

把请求 JSON 写到临时文件，避免 shell 引号转义出错；`curl` 将服务返回的 JSON 保存到 `/tmp/first_resp.json`，同时输出 HTTP 状态码和耗时。

```bash
cat > /tmp/first_req.json <<'EOF'
{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"你好，请用一句话介绍你自己。"}],"max_tokens":128,"temperature":0}
EOF

curl -sS -m 180 -H 'Content-Type: application/json' \
  -d @/tmp/first_req.json \
  http://127.0.0.1:18000/v1/chat/completions \
  -o /tmp/first_resp.json -w "http=%{http_code} time=%{time_total}s\n"
```

请求字段说明：

| 字段 | 含义 |
| --- | --- |
| `model` | 必须与服务 `/v1/models` 中的 `id` 一致：`qwen4-35b-a3b` |
| `messages` | OpenAI 风格对话消息数组；这里是单轮 user 消息 |
| `max_tokens` | 最多生成的 token 数 |
| `temperature` | 采样温度；设为 0 方便复现 |

本次返回的预期状态是 HTTP 200，耗时约 1.67 秒（首次请求的耗时不是基准性能数据）：

```text
http=200 time=1.673476s
```

### 6.2 读取模型回答

响应是 JSON，模型回答位于 `choices[0].message.content`。可以用 Python 只打印关键字段：

```bash
python3 - <<'PY'
import json
d = json.load(open('/tmp/first_resp.json'))
msg = d['choices'][0]['message']
print('content:', msg.get('content'))
print('reasoning:', msg.get('reasoning'))
print('usage:', d.get('usage'))
print('finish_reason:', d['choices'][0].get('finish_reason'))
PY
```

本次模型返回的内容示例：

```text
content:  你好！我是千问，由阿里巴巴集团自主研发的大语言模型，可以陪你聊天、解答问题、协助创作和分析各种任务。有什么我可以帮你的吗？
```

响应中还能看到：

| 字段 | 本次含义 |
| --- | --- |
| `choices[0].message.content` | 模型最终回答文本 |
| `choices[0].message.reasoning` | 模型思考内容（本次 usage 中 `reasoning_tokens` 为 66） |
| `usage.prompt_tokens` | 输入 prompt token 数（本次 29） |
| `usage.completion_tokens` | 输出 token 总数（本次 101） |
| `finish_reason` | 结束原因，本次为 `stop` |

看到非空 `content` 且 `finish_reason` 为 `stop`，说明从环境、构建、依赖、权重到 API 服务的整个链路已经跑通。

### 6.3 关于 Python 客户端

第一条请求用 `curl` 验证最直观，因为能直接看到 HTTP 状态码和原始 JSON。如果应用代码里接入，等价方式是用 Python 的 `urllib.request` 或 `requests` 向同一个 URL `http://127.0.0.1:18000/v1/chat/completions` 发送相同的 JSON，读取响应中的 `choices[0].message.content`。也可以使用 OpenAI 兼容客户端，把 `base_url` 设为 `http://127.0.0.1:18000/v1`、`api_key` 设为占位字符串（本服务默认不校验 key）。

---

## 附录 A · 常见问题排查

下面都是本次实际遇到或实际验证过的现象，按“现象 → 原因 → 处理”记录。

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `libmpi.so.40: cannot open shared object file` | 当前 shell 没有沐曦库路径 | 导出 `LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib:$LD_LIBRARY_PATH` |
| 找不到 `CUDA Toolkit`、`CUDA_CUDART_LIBRARY`、`CUDAToolkit_VERSION` 等 | CMake 未加载沐曦兼容模块或缺少兼容变量 | 完成 Phase 3，确认 `which cmake_maca` 指向 `/data/kernvane-cmake-fix/bin/cmake_maca`，换一个新的空输出目录重建 |
| `Unknown CMake command "cuda_select_nvcc_arch_flags"` | 未显式加载 `select_compute_arch.cmake` | 检查 `maca.cmake` 的 `include(...)` 和 `CMAKE_PROJECT_vllm_extensions_INCLUDE` |
| `CUDA_DETECT_INSTALLED_GPUS` 的 `try_run` 失败 | 自动探测 GPU 架构不可用 | 设置 `TORCH_CUDA_ARCH_LIST=8.0`（来自 `torch.cuda.get_device_capability(0)`） |
| `CUDA_nvrtc_LIBRARY-NOTFOUND` / `CUDA::cudart` 不存在 | 无独立 NVRTC 与标准 CUDA 工具链 | 使用 Phase 3 的 `maca.cmake` 库映射和包装脚本 |
| `mcoplib` 提示 `Release maca version incompatibility` | 容器 MACA 3.9.0.31 与 Torch 2.13 私有包构建号不同 | 确认 `MACA minimum compatibility check passed`；若出现符号/算子错误再调整 SDK 与包版本 |
| `deep_ep` / `deep_gemm` 缺失，`lmcache` 版本告警 | 索引缺少 Torch 2.13 对应版本，lmcache 有可选依赖和版本上限 | 本次单卡部署和第一条请求不受影响；启用相关功能时再处理 |
| `The checkpoint ... model type qwen4_moe but Transformers does not recognize this architecture` | 当前 transformers 5.20.2 只支持 `qwen4_exp` 配置类 | 使用 Phase 4.5 的软链接适配目录修改 `config.json` 的 `model_type`/`architectures` |
| `--tokenizer-mode qwen4` 不存在或没有 `Qwen4Renderer` | 使用了较早的 Kernvane 提交（如 `da11b22`） | 更新到包含 PR #80 的提交（本次为 `0f80501` 或更新 main）；`plan` 后重新构建安装 wheel |
| `ValueError: Qwen4Exp PD currently requires the native NixlConnector.` | 启用 CPU KV Offload 时 `OffloadingConnector` 被 P/D 校验拦截 | 按 Phase 5.4 修改 `pd.py` 和 `qsa.py`，重新构建安装或修改已安装包 |
| `Unknown vLLM environment variable detected: VLLM_METAX_...` | Issue #72 提到的一些环境变量在当前 main 已不存在或改名 | 不设置不存在的变量，以当前 `vllm_metax/envs.py` 为准 |
| 启动很久没有新日志 | 首次运行可能在进行 `mxcc` JIT 编译或 CUDA Graph capture | 用 `ps` 看 `EngineCore` CPU 占用、`mx-smi` 看显存；本次首次启动超过 10 分钟 |
| `/dev/shm` 空间不足或残留 `vllm_offload_*.mmap` | CPU KV Offload 需要 14 GiB 左右 `/dev/shm` | 确认 `df -h /dev/shm` 至少 16 GiB；停止服务后清理残留进程与 mmap 文件 |
| 显存不足 OOM | BF16 权重放不下，或 `max-model-len`/并发/缓存设置过大 | 使用 INT8 权重和 `--engram-config '{"cpu_offload":true}'`；先降低 `max-model-len`、`max-num-seqs` 验证，再逐步放大 |

### 停止服务与清理

需要停止当前服务时，先按进程名或 PID 结束 API server；确认 GPU 显存释放后再启动新配置：

```bash
pkill -TERM -f 'vllm.entrypoints.openai.api_server' || true
sleep 5
pkill -KILL -f 'vllm.entrypoints.openai.api_server' || true
mx-smi
```

启动新配置前清理可能残留的 `/dev/shm/vllm_offload_*` 文件（确认没有服务正在使用）：

```bash
ls -lh /dev/shm/vllm_offload_* 2>/dev/null || true
```

## 附录 B · 参考基线（Issue #72，未在本文环境复测）

以下数据全部引用 [Issue #72](https://github.com/ccf-ai-infra/kernvane/issues/72)，用于说明 Kernvane 在该场景下的目标能力，**不是**本教程环境的实测结果。该实验使用单卡 C550、MACA `3.10.3.x` / Torch `2.13.0+metax3.10.3.3`、`Qwen4-35B-A3B-Apsara-INT8-MTP1207-exp` 权重、14 GiB Native CPU KV Offload 和 48 档 CUDAGraph；与本文环境（MACA 3.9.0.31 / Torch 2.13.0+metax3.10.1.3、`Apsara-Stack/Qwen4-35B-A3B-INT8`）存在差异，不能直接作数值对比。

| 指标 | Issue #72 报告值 | 说明 |
| --- | --- | --- |
| 单卡 KV 容量 | HBM 1,135,594 tokens（7.32 GiB）+ CPU 约 2.24M tokens（14 GiB）≈ 3.37M tokens | 混合 QSA/GDN/PLE 状态 |
| C=1 489K 冷 Prefill | TTFT 28.99 s，16,863 tok/s | 原始文本，冷缓存 |
| C=8 长上下文 | 4K TTFT 3.59 s；34K 13.10/14.53 s；68K 22.22/29.58 s；135K 39.02/59.48 s | 同时给出 TPOT 与聚合吞吐 |
| C=32 稳态 Decode | 502–940 tok/s，p50=743.5，峰值 1,134.2 tok/s，MTP 平均接受长度 3.201 | 30s 采样窗口 |
| CPU KV Offload 回载 | 冷启 4.52 s → 回载 0.35 s（12.9×）；CPU→GPU 44.04 GB/s、GPU→CPU 50.19 GB/s | 75K 针刺，强制 HBM 淘汰后回查 |
| AutomationBench v1.0.6 | Pass Rate 50.17%（301/600），Average Score 83.45%，Prefix Cache 命中 66.21%，单轮 2h16m38s | C=32，600 tasks |
| 长上下文精度 | `probe_recall_blindness` 202/202；128K completion needle PASS；165K–330K chat needle 5/5 PASS | 严格无损设置 |

如果要自行测量这些性能，请先按 Phase 5.4 启动完整基线配置，并遵循以下原则：固定权重、输入 token 数、并发数、输出预算，一次只改变一个变量；用服务端指标确认冷请求的缓存命中为 0；TTFT 必须用流式请求记录第一个有效输出 token 的时间，TPOT 用首尾 token 时间差除以输出 token 数减一估算。
