# 在一张沐曦 C550 上运行 Qwen4-35B-A3B：从源码到可推理环境

## 认识 Kernvane

假设你要给自己的应用接入 Qwen4。用户发来一份很长的文档时，你希望模型尽快读完并开始回答；多人同时提问时，你希望每个人都能持续收到回复。

这两个目标对应推理的两个阶段。**Prefill** 处理输入，长文档会增加这一阶段的工作量。**Decode** 反复生成后续 token，影响回答出现的速度。Kernvane 围绕这两个阶段优化沐曦 GPU 上的推理性能。它把负责调度请求的 vLLM、负责对接沐曦 MACA 平台的后端和执行具体计算的 GPU 算子放在同一份代码里，让开发者能用配套的版本启动服务，再逐项测试优化效果。

已有实验能做到什么？[单卡实验记录 #72](https://github.com/ccf-ai-infra/kernvane/issues/72) 使用一张 64 GiB 的 C550 和特定 INT8 实验权重。一次约 48.9 万 token 的长输入在没有可复用前缀缓存时，约 **29 秒**返回第一个 token。另一组测试中，32 路并发合计峰值生成速度达到 **1,134.2 tokens/s**。前者描述读完长输入后用户要等多久，后者描述整张卡同时服务多路请求的能力。

**本教程的目标是让一张 C550 上的 Qwen4-35B-A3B 回答第一个问题。** 从源码到回答，中间有几件事要分别验证：Python 能把计算交给 GPU；编译工具能找到沐曦版 PyTorch 和 MACA；Kernvane 能构建并安装；运行时依赖完整；最后才是加载模型并启动服务。

> **当前进度 · Phase 4 完成（构建、安装、依赖检查）。** 三个 Kernvane wheel 已在本环境中构建并安装，核心运行时包可以正常导入，GPU 计算正常。Phase 5 的单卡部署与 Phase 6 的推理验证尚未进行。上面的性能数字仅供了解项目，不是本教程环境的实测成绩。

本文只需要复制标有 `bash` 的命令块。输出块（`text`）和表格用于对照，不需要粘贴进终端。

---

## Phase 1 · 确认设备和源码版本

### 1.1 进入分配到 C550 的容器

下文命令都在同一个 Linux 容器的 Bash 中执行，工作目录为 `/data`。如果使用模力方舟，可从实例的 Web 终端进入；需要从 Windows 通过 SSH 登录时，参见[容器准备记录](./qwen4-c550-setup.md)。

先确认 GPU、可用磁盘和镜像自带的 Python。记录原始版本，便于判断后面哪些变化来自虚拟环境。

```bash
cd /data
mx-smi
df -h /data
python --version
python -c 'import torch; print(torch.__version__, torch.cuda.device_count())'
```

本次环境：一张 **MetaX C550（64 GiB）**，Python **3.12**，MACA SDK **3.9.0.31**，驱动工具 `mx-smi` 显示 `Memory-Usage 860 / 65536 MiB`，`GPU-State Available`。原镜像自带的 Torch 是 **2.10.0+metax3.9.0.8** 系列，镜像里还预装了 `vllm_metax 0.30.0` 和一批为 Torch 2.10 编译的沐曦私有算子包。

记录原始版本的目的是知道镜像"出厂状态"。后面我们会创建独立虚拟环境，镜像里的 Torch 2.10 和 vLLM 0.30 不会被使用。

若 `mx-smi` 看不到设备，先核对实例分配。后面的任何 CMake 参数都无法让容器获得 GPU。

### 1.2 获取源码，读取构建计划

已有 `/data/kernvane` 的读者跳过克隆。新环境可联网时运行下面的命令。它把源码放在容器中，模型权重需要单独准备。

```bash
git clone https://github.com/ccf-ai-infra/kernvane.git /data/kernvane
```

进入仓库并记录提交、工作区状态和项目要求。`plan` 只读取构建计划、检查版本与运行时选择，不安装软件，也不编译。

```bash
cd /data/kernvane
git rev-parse HEAD
git status --short
python tools/kernvane.py plan
```

本次 checkout 为 `da11b2241fe7eeaf85fb8d25961cfa35e1c074ea`。复现时请以自己仓库的实际输出为准：

```text
{
  "checkout": "da11b2241fe7eeaf85fb8d25961cfa35e1c074ea",
  "engine_version": "0.33.0+empty.kernvane.gda11b2241fe7",
  "backend_version_base": "0.33.0+kernvane.gda11b2241fe7.precompiled",
  "kernels_version": "0.1.0+kernvane.gda11b2241fe7",
  "provider": "precompiled",
  "runtime": {
    "id": "metax3.10.1.3-torch2.13",
    "status": "validated",
    "torch": "2.13.0+metax3.10.1.3"
  },
  ...
}
```

| 计划中的字段 | 怎样使用 |
| --- | --- |
| `lock.engine.ref = v0.33.0` | 确认项目基于哪个 vLLM 版本 |
| `provider = precompiled` | 使用预编译算子方案，仍需构建项目的安装包 |
| `lock.build.python = 3.11 / 3.12` | 本次继续使用 3.12 |
| `runtime.torch = 2.13.0+metax3.10.1.3` | 安装时必须保留加号后的完整版本标识 |
| `runtime.status = validated` | 项目登记为已验证的运行时组合，仍需在当前容器逐项验证 |

`engine_pristine: false` 表示源码引擎目录相对锁定的上游基线做过修改，这是 Kernvane 的正常状态。工作区是否有未提交改动，要看 `git status --short`。构建脚本会检查工作区，所以后面所有测试文件和兼容配置都放在仓库外，不改动 Kernvane 源码，也不改系统 SDK。

### 1.3 提前了解模型权重

按 350 亿参数、每个参数 2 字节估算，BF16 权重约需 **65.2 GiB**，已经超过一张 C550 的 64 GiB 显存，还要给 KV cache 和其他运行时数据留空间。名称中的 **A3B** 指每个 token 激活约 30 亿参数，不能按这个数字估算全部权重占用。

Issue #72 使用的是特定 INT8 权重 `Qwen4-35B-A3B-Apsara-INT8-MTP1207-exp`。它的公开下载地址或挂载路径需要你在启动前自行确认。**没有权重也可以完成本文 Phase 2 至 Phase 4 的全部环境验证。**

---

## Phase 2 · 让 PyTorch 在 C550 上完成一次计算

### 2.1 创建独立虚拟环境

镜像原有的 Python 环境里装着 Torch 2.10 和 vLLM 0.30。Kernvane 计划要求 Torch 2.13，所以需要隔离环境。

```bash
python -m venv /data/kernvane-env
source /data/kernvane-env/bin/activate
python -m pip install 'torch==2.13.0+metax3.10.1.3' \
  --index-url https://repos.metax-tech.com/r/maca-pypi/simple
python -m pip install numpy packaging wheel ninja cmake
```

每条命令的作用：

- `python -m venv /data/kernvane-env` 创建一个新的 Python 3.12 虚拟环境，放在 `/data`（持久化目录）。
- `source .../activate` 激活它。提示符会带上 `(kernvane-env)`，之后的 `python` 和 `pip` 都指向这个环境。
- `pip install 'torch==2.13.0+metax3.10.1.3'` 从沐曦 PyPI 源码安装与 Kernvane `plan` 匹配的 Torch。注意版本号里的 `+metax3.10.1.3` 不能省略，也不要安装普通 NVIDIA CUDA 版本的 torch。
- 第二行安装构建和打包需要的基础 Python 工具：NumPy、packaging、wheel、ninja、cmake。本次得到 CMake 4.5.1。

> **注意：这个 venv 没有使用 `--system-site-packages`。**
>
> 这样隔离更干净，但也意味着镜像里那些为 Torch 2.10 编译的沐曦私有包（`mcoplib`、`flash_attn`、`triton` 等）在新 venv 里**不可见**。Phase 4.3 会专门安装与 Torch 2.13 匹配的版本。
>
> 不要通过 `pip install` 安装普通 NVIDIA CUDA 版本的 `flash-attn`、`triton` 等包，也不要覆盖这里已经验证成功的沐曦版 Torch。

### 2.2 验证 GPU 计算与架构信息

先确认当前 Python 解释器来自 venv，再让 GPU 真的算一次矩阵乘法。`synchronize()` 会等待计算结束，避免只看到任务已提交就判断成功。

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

预期输出（路径与版本号以你的环境为准）：

```text
Python /data/kernvane-env/bin/python
Torch 2.13.0+metax3.10.1.3
GPU MetaX C550
Capability (8, 0)
Arch list ['sm_80']
Matmul OK torch.Size([1024, 1024])
```

记下 `Capability (8, 0)` 和 `Arch list ['sm_80']`。这是沐曦 Torch 兼容层返回的架构信息，Phase 3 会把它填给 `TORCH_CUDA_ARCH_LIST`，用来跳过自动探测 GPU 的步骤。它**不是**沐曦原生编译目标，不要把 `sm_80` 传给 `CUCC_TARGETS`。

导入 torch 时可能出现 `Could not find flash_attn package installed` 的警告。它提示还没有安装注意力算子包，不影响当前矩阵乘法，Phase 4.3 会补齐这个依赖。

---

## Phase 3 · 让 CMake 能找到沐曦版 PyTorch

### 3.1 为什么需要兼容层

Kernvane 构建时要通过 `cmake_maca` 调用沐曦 SDK 的 CMake 兼容模块，查找 PyTorch 的头文件、库以及 CUDA 风格的工具链。直接构建会在配置阶段遇到一系列"找不到"的问题，典型现象如下：

| 现象 | 原因 | 解决位置 |
| --- | --- | --- |
| 找不到 CUDA Toolkit、`CUDA_NVCC_EXECUTABLE`、`CUDA_INCLUDE_DIRS` | 默认 CMake 模块路径里没有沐曦的 CUDA 兼容模块 | 把 `$MACA_PATH/tools/cu-bridge/cmake_module/maca` 放到模块搜索路径最前 |
| `CUDA_CUDART_LIBRARY-NOTFOUND` | 沐曦把 CUDA runtime 映射到 `libmcruntime.so`，不叫 `libcudart.so` | 在 SDK 的 `FindCUDA.cmake` 映射之外，显式补 `CUDA_cudart_LIBRARY` |
| `CUDAToolkit_VERSION` 缺失 | Torch 自带的 `FindCUDAToolkit.cmake` 会另做版本探测，而这里没有标准 CUDA Toolkit | 指定兼容版本 `11.6.0`（见下） |
| `Unknown CMake command "cuda_select_nvcc_arch_flags"` | Torch 需要这个函数，但默认没有加载 | 显式 `include(.../FindCUDA/select_compute_arch.cmake)` |
| `CUDA_DETECT_INSTALLED_GPUS` 内部 `try_run` 失败 | 自动探测 GPU 架构在本环境不可用 | 设置 `TORCH_CUDA_ARCH_LIST=8.0`，跳过自动探测 |
| `CUDA_nvrtc_LIBRARY-NOTFOUND` | 本环境没有独立的 `libnvrtc` | 依据 SDK 的 `tools/cu-bridge/tools/link.json` 映射，将 NVRTC 也指向兼容库 |
| `CUDA::cudart` target 不存在 | Torch 的 CMake 目标需要这个导入库 | 通过上面的库变量和兼容模块补齐链接目标 |

为了不修改 Kernvane 源码，也不改动 `/opt/maca` 系统 SDK，我们在仓库外创建两个兼容文件：`maca.cmake` 和包装脚本 `cmake_maca`。这是本环境成功构建 v6 所用的配置。

> 其中手动指定的 `11.6.0` 版本和库映射属于**当前环境的兼容性处理**，并非适用于所有 MACA 环境的官方方案。换容器、换 SDK 或换 Torch 后需要重新核对。

### 3.2 设置当前终端的工具路径

重新连接同一容器后也可以从这里恢复环境。`MACA_PATH` 指向 SDK；`CUDA_HOME` 等变量指向 cu-bridge，它提供 CUDA 风格的工具入口，实际编译器由沐曦提供；`LD_LIBRARY_PATH` 让 Python 和构建产物能找到沐曦运行时库（交互式 Bash 登录时 `~/.bashrc` 通常已经设置过，放在这里可以保证脚本中同样生效）。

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

本次 `nvcc` 位于 `/opt/maca/tools/cu-bridge/bin/nvcc`，输出 `mxcc version 1.0.0`。`cmake_maca` 实际会选择容器生成的 `cucc`，路径由容器决定，无需照抄。

再确认 SDK 的库映射和文件确实存在：

```bash
grep -n 'set(CUDA_CUDART_LIBRARY ' "$CUDA_HOME/cmake_module/maca/FindCUDA.cmake"
ls -l "$MACA_PATH/lib/libmcruntime.so" "$CUDA_HOME/include/cuda_runtime.h" \
      "$CUDA_HOME/tools/link.json"
```

第一条应看到 SDK 把 `CUDA_CUDART_LIBRARY` 指向 `/opt/maca/lib/libmcruntime.so`。找不到独立的 `libcudart.so` 是正常的，不需要创建系统软链接。

### 3.3 创建兼容的 CMake 配置文件

下面的命令写入 `/data/kernvane-cmake-fix/maca.cmake`。它会在正式构建的 CMake 工程加载时被 `CMAKE_PROJECT_vllm_extensions_INCLUDE` 自动 include。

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

每一项的作用：

- `list(PREPEND CMAKE_MODULE_PATH ...)`：让 CMake 优先搜索沐曦 SDK 的 `cmake_module/maca`，找到沐曦定制的 `FindCUDA.cmake`。
- `include(.../select_compute_arch.cmake)`：补上 Torch 需要的 `cuda_select_nvcc_arch_flags` 函数。
- `CUDA_cudart_LIBRARY`：CUDA runtime 映射到 `/opt/maca/lib/libmcruntime.so`。
- `CUDA_nvrtc_LIBRARY`：本环境无独立 NVRTC，按 SDK `link.json` 的映射同样指向 `libmcruntime.so`。
- `CUDA_cuda_driver_LIBRARY`：驱动库指向 cu-bridge 的 `libcuda.so`。

### 3.4 创建 `cmake_maca` 包装脚本

Kernvane 的 `setup.py` 会强制传入 `-DCMAKE_CUDA_COMPILER=...`，而本环境需要让 `cmake_maca` 自己选择 `cucc`。下面的包装脚本做两件事：过滤掉 `CMAKE_CUDA_COMPILER` 参数；给非查询类 CMake 调用追加兼容变量并注入 3.3 的 `maca.cmake`。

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
| `CUDA_CUDART` | Torch 自带的 `FindCUDAToolkit.cmake` 查询这个变量；SDK 设置的 `CUDA_CUDART_LIBRARY` 是另一个变量 |
| 三个 `11.6.0` 版本参数 | 绕过版本探测失败。实际 MACA 版本是 `3.9.0.31`，这里填的是兼容探测值 |
| `TORCH_CUDA_ARCH_LIST=8.0` | 来自 Phase 2 查到的兼容架构，跳过 `try_run` |

确认 `PATH` 中最先找到的是包装脚本，而不是 SDK 自带的同名工具：

```bash
which cmake_maca
```

预期输出为 `/data/kernvane-cmake-fix/bin/cmake_maca`。如果显示 `/opt/maca/...` 下的路径，检查 3.2 中 `export PATH=/data/kernvane-cmake-fix/bin:...` 是否在当前终端生效。

### Phase 3 验收

不需要单独跑 CMake 测试工程；下一步正式构建日志中出现下面两条，说明兼容层已生效：

```text
-- Kernvane MACA compatibility configuration v6 loaded
-- Configuring done
-- Generating done
```

---

## Phase 4 · 构建并安装 Kernvane

### 4.1 正式构建三个 wheel

`kernvane.py build` 会把当前提交导出到临时目录构建，不会修改你的工作区。它需要三个产物同时来自同一个提交：`vllm`、`vllm-metax`、`kernvane-kernels`。

输出目录必须在仓库外，且是**空的**新目录。每次都换一个未使用过的目录名，避免旧 CMake 缓存干扰。

```bash
cd /data/kernvane
set -o pipefail
python tools/kernvane.py build \
    --output /data/kernvane-wheels-v6 \
    --jobs 2 2>&1 | tee /data/kernvane-build-v6.log
echo "Build exit code: $?"
```

- `set -o pipefail` 让管道中构建失败时也能拿到非零退出码（否则 `tee` 成功会掩盖构建失败）。
- `--output ...` 指定 wheel 输出目录。
- `--jobs 2` 限制并行编译任务数，降低内存压力。
- `tee` 同时把日志输出到屏幕并保存到 `/data/kernvane-build-v6.log`，方便排查。

首次构建耗时较长。构建成功时退出码为 `0`，并看到：

```text
Successfully built vllm
Successfully built vllm_metax
Successfully built kernvane-kernels
```

检查产物：

```bash
ls -lh /data/kernvane-wheels-v6
cat /data/kernvane-wheels-v6/build.json
```

应生成三个 wheel 和一个 `build.json`：

```text
vllm-0.33.0+empty.kernvane.gda11b2241fe7-cp312-cp312-linux_x86_64.whl
vllm_metax-0.33.0+kernvane.gda11b2241fe7.precompiled.maca3.9.0.31.torch2.13.0-cp312-cp312-linux_x86_64.whl
kernvane_kernels-0.1.0+kernvane.gda11b2241fe7-py3-none-any.whl
build.json
```

`build.json` 记录了本次构建的 commit、provider、Torch 运行时、SDK 版本、架构和每个 wheel 的 SHA-256。本次关键字段：

```json
{
  "checkout": "da11b2241fe7eeaf85fb8d25961cfa35e1c074ea",
  "provider": "precompiled",
  "runtime": { "id": "metax3.10.1.3-torch2.13", "torch": "2.13.0+metax3.10.1.3" },
  "environment": { "maca": "3.9.0.31", "arch": "xcore1002", "jobs": 2 }
}
```

构建失败时先看日志里的第一条 `CMake Error` 或 `FAILED:`，而不是最后一条。如果报的是 Phase 3 处理过的工具链错误，确认 `which cmake_maca` 指向包装脚本、环境变量已导出，并换一个新的输出目录重试。

### 4.2 安装三个 wheel

先确认当前激活的是 `/data/kernvane-env`，然后使用 `--no-index --no-deps` 安装。这两个参数表示只安装本地 wheel 本身、不从网络解析依赖；运行时依赖在 4.3 单独处理。

```bash
source /data/kernvane-env/bin/activate
python -m pip install --no-index --no-deps /data/kernvane-wheels-v6/*.whl
```

预期看到：

```text
Successfully installed kernvane-kernels-0.1.0+kernvane.gda11b2241fe7 \
  vllm-0.33.0+empty.kernvane.gda11b2241fe7 \
  vllm-metax-0.33.0+kernvane.gda11b2241fe7.precompiled.maca3.9.0.31.torch2.13.0
```

查看已安装的版本：

```bash
python -m pip list | grep -Ei "vllm|kernvane|mcoplib|torch|triton|flash|transformers"
```

此时只会看到三个 Kernvane 包和 `torch`，其他沐曦算子包和公共依赖还没有安装。直接 `pip check` 会报大量缺失，这是正常的下一步工作。

### 4.3 安装运行时依赖

这一步分两部分：先装沐曦私有的、与 Torch 2.13 匹配的算子包，再用项目自带命令装公共 Python 依赖。

#### 4.3.1 安装 Torch 2.13 对应的沐曦私有 wheel

项目的 `requirements/maca_private.txt` 列出了 `validated` 运行时需要的私有包，来源是沐曦 PyPI。里面有两项在当前索引上无法匹配：

- `deep_gemm==0.5.0+maca3.10.1.0`：索引上没有这个版本（只有 `1.0.0` 或 Torch 2.10/2.8/2.4 的构建）。
- `deep_ep==1.0.0+metax3.9.0.11torch2.10`：只提供 Torch 2.10 等构建，没有 Torch 2.13 版本。

先把这两行过滤掉生成一份临时清单，再用 `--no-deps` 安装其余私有包。`--no-deps` 很重要：这些包的 Python 依赖统一交给 4.3.2 的 `kernvane.py deps` 处理，否则解析器会被版本约束卡住。

```bash
cd /data/kernvane
grep -vE '^(deep_gemm|deep_ep)==' requirements/maca_private.txt \
  > /data/kernvane-private-torch213.txt

python -m pip install --no-deps -r /data/kernvane-private-torch213.txt \
  --extra-index-url https://repos.metax-tech.com/r/maca-pypi/simple \
  --trusted-host repos.metax-tech.com
```

这一步会下载数 GB 的算子 wheel（`flash_attn`、`triton`、`flashinfer`、`mamba_ssm` 等），在较慢的网络下可能需要几分钟到十几分钟。`torch` 已满足会被跳过。

安装完成后核对关键包：

```bash
python -m pip list | grep -Ei "mcoplib|triton|flash|apex|mamba|mctlass|tile|maca"
```

本次安装到的版本（节选）：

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

> **关于 MACA 版本提示。** 当前容器 SDK 是 `3.9.0.31`，Torch 是 `metax3.10.1.3`，而索引上 Torch 2.13 的 `mcoplib` 是 `maca3.10.0.27` 构建。导入时 `mcoplib` 会打印：
>
> ```text
> WARNING: Release maca version incompatibility, building env maca=3.10, building env maca=3.9.
> INFO: MACA minimum compatibility check passed: 3.9.0 >= 3.8.2.
> ```
>
> 最低兼容检查通过、`mcoplib` 可以导入，因此继续。这是当前环境需要重点观察的运行时兼容性风险：如果 Phase 5 启动时出现算子或符号报错，回到这里核对 SDK 与私有包版本是第一步。

#### 4.3.2 安装公共运行时依赖

`kernvane.py deps` 会读取项目生成的公共依赖清单，并用当前环境里已安装的私有包版本作为约束（constraints）来进行安装；它不会改动 `requirements/` 目录下的文件。由于使用 precompiled provider，它必须先能看到 `mcoplib`，所以顺序一定是先 4.3.1 再这一步。

```bash
cd /data/kernvane
python tools/kernvane.py deps --provider precompiled
```

网络较慢时建议放到后台并记录日志，避免终端断开导致看不到进度：

```bash
cd /data/kernvane
setsid nohup bash -c '
  source /data/kernvane-env/bin/activate
  cd /data/kernvane
  python tools/kernvane.py deps --provider precompiled
' > /data/kernvane-deps.log 2>&1 < /dev/null &
tail -f /data/kernvane-deps.log
```

它会安装 `transformers`（本次 5.20.2）、`tokenizers`、`fastapi`、`aiohttp`、`compressed-tensors`、`xgrammar`、`openai`、`pydantic`、`safetensors` 等公共依赖。结束时日志末尾应出现 `Successfully installed ...`。如果它报告 `deep_ep`/`deep_gemm` 为 validation gaps，是 4.3.1 已说明的缺口。

#### 4.3.3 补齐几个小依赖

`kernvane.py deps` 之后，个别私有包自身的 Python 依赖还没有被拉进来。用一条命令补齐，并把 `z3-solver` 限制在 `tilelang` 要求的范围内：

```bash
python -m pip install pybind11 msgpack ml-dtypes 'z3-solver>=4.13.0,<4.15.5'
```

- `pybind11`：`mcoplib` 的依赖。
- `msgpack`：`mooncake-transfer-engine` 的依赖。
- `ml-dtypes`、`z3-solver`：`tilelang` 的依赖，版本需要满足 `tilelang` 的约束。

#### 4.3.4 检查依赖状态

先确认 MP 库路径在当前 shell 生效（新开的非交互终端不会自动读取 `~/.bashrc`）：

```bash
export MACA_PATH=/opt/maca
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib:$LD_LIBRARY_PATH
export PATH=/opt/maca/mxgpu_llvm/bin:/opt/maca/ompi/bin:/opt/maca/ucx/bin:/opt/mxdriver/bin:$PATH
```

然后做导入测试：

```bash
source /data/kernvane-env/bin/activate
for m in torch triton mcoplib flash_attn flash_attn_3 flash_mla flashinfer \
         transformers compressed_tensors vllm_metax kernvane_kernels vllm; do
  echo ">>> $m"
  timeout 40 python -c "import $m; print('OK', getattr($m, '__version__', ''))" 2>&1 | tail -3
  echo "rc=$?"
done
```

所有模块都应该输出 `OK` 且 `rc=0`。`mcoplib` 还会打印版本和兼容性检查信息，按 4.3.1 的说明确认它输出 `MACA minimum compatibility check passed`。

再运行依赖检查：

```bash
python -m pip check
```

本次仍有以下几类告警，属于已知状态：

```text
vllm-metax ... requires deep-ep, which is not installed.
vllm-metax ... requires deep-gemm, which is not installed.
lmcache ... requires aiofile, which is not installed.
... (lmcache 的其他可选依赖与版本上限冲突)
```

- `deep_ep`、`deep_gemm`：当前沐曦索引没有 Torch 2.13 版本，暂缺；单卡推理是否用到它们，需要 Phase 5 启动时验证。
- `lmcache` 的告警：它属于 KV cache / PD 分离连接器，带有较多可选依赖和版本上限。如果 Phase 5 不启用 lmcache 相关功能，可以先不处理；若启动时报错，再按报错补齐。

如果导入时出现 `libmpi.so.40: cannot open shared object file`，通常是当前 shell 没设置 `LD_LIBRARY_PATH`，回到本节开头导出即可。

### Phase 4 验收与交接

走到这里，当前状态是：

- `/data/kernvane` 位于 `da11b2241fe7`，源码未被修改。
- 构建兼容层位于 `/data/kernvane-cmake-fix/`。
- 成功构建产物位于 `/data/kernvane-wheels-v6/`，构建日志为 `/data/kernvane-build-v6.log`。
- `/data/kernvane-env` 中安装了三个 Kernvane wheel、Torch `2.13.0+metax3.10.1.3`、与 Torch 2.13 匹配的沐曦私有算子包和公共运行时依赖。
- `python -m pip check` 只剩 `deep_ep`、`deep_gemm` 和 `lmcache` 相关告警。
- 原镜像的 Torch 2.10 环境、`/opt/maca` SDK 和 `/data/kernvane` 源码均未改动。

**下一次从这里继续（Phase 5 前置检查）：**

1. 确认实际可用的 Qwen4-35B-A3B 量化权重路径（Issue #72 使用 INT8 实验权重，当前环境尚未确认）。
2. 检查模型架构、量化格式、分词器、权重分片与 64 GiB 显存是否匹配。
3. 配置并启动单卡推理服务，观察 `mcoplib` 与 SDK 版本差异是否带来运行时问题。

---

## Phase 5 · 核对权重并启动 Qwen4 单卡服务

（待实测后补充）

## Phase 6 · 发送首个请求并验证回答

（待实测后补充）
