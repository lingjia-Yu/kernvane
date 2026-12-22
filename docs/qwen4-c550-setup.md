# 在一张沐曦 C550 上准备 Qwen4-35B-A3B 推理环境

第一次用云端 GPU，最容易混淆的是三个问题。代码放在哪台机器上？镜像里已经有 vLLM，为什么还要构建 Kernvane？换了 PyTorch，到底验证了什么？本文用一次真实的模力方舟单卡配置过程逐步回答。

**本篇的完成标志**是让 Kernvane 指定版本的 PyTorch 在 C550 上完成一次矩阵乘法。走到这里，你已经准备好了源码和独立的 Python 环境，可以开始排查构建问题。本文最后附上重新构建的命令，构建结果尚待确认。模型权重、服务启动和性能测试留到实测后再写。

## 认识 Kernvane

假设你想给应用接入 Qwen4。用户上传长文档后，要等多久才能看到第一个字？多人同时提问时，整张卡每秒能生成多少内容？

模型先处理输入，这个阶段叫 **Prefill**。之后模型逐步生成新的 token，这个阶段叫 **Decode**。Kernvane 围绕这两个阶段优化沐曦 GPU 上的推理。项目把调度请求的 vLLM 引擎、对接沐曦平台的后端和执行具体计算的 GPU 算子放在同一份源码里，开发者可以构建一套配合使用的组件。

[项目单卡实验记录 #72](https://github.com/ccf-ai-infra/kernvane/issues/72) 展示了这一方向的效果。使用特定 INT8 实验权重时，约 48.9 万 token 的输入在没有可复用前缀缓存的情况下，首个 token 的等待时间约为 29 秒。另一组实验在 32 路并发下测得合计峰值生成速度 1,134.2 tokens/s。这两组数据来自项目实验，不能当作本文环境的实测成绩。

从空容器到应用收到回复，要依次完成环境检查、源码获取、构建与安装、权重准备、启动服务、发送请求。我们这次停在**构建前的环境验证**。平台预装的 vLLM 是 0.30.0，当前 Kernvane 源码基于 0.33.0。直接运行镜像里的 vLLM，无法证明当前检出的 Kernvane 代码已生效。

## 1. 选择算力和镜像

本次使用 Windows 电脑，通过 PowerShell 登录模力方舟的 Linux 容器。电脑负责输入命令和传输代码，编译、安装和 GPU 计算都在云端完成。跟着做只需要一个 SSH 终端，传文件时再开一个本地窗口即可。

在模力方舟组织工作台打开「算力容器」。已有运行中的实例可以直接复用。新建实例时，本次选择的配置如下。

| 项目 | 本次选择 |
| --- | --- |
| GPU | 沐曦 MetaX C550，64 GiB × 1 |
| 镜像菜单 | vLLM → 0.30.0 → Python 3.12 → maca 3.9.0.1010 |
| 容器系统 | Ubuntu 24.04.1 LTS，x86_64 |
| 工作目录 | /data |

镜像菜单、驱动工具和 Python 包会分别显示自己的版本号。先记录每个位置的原始输出，后面定位问题会用到。这里选择的是本次实际使用的镜像，整套构建兼容性仍在验证。

根据本次容器的登录提示，重启或更换镜像时，只有 `/root` 和 `/data` 被列为持久化目录。我们统一使用 `/data`。实例到期或余额不足被销毁时，持久化目录也可能被清空。重要源码和日志要另存一份。更换镜像后还要复查 Python 和系统依赖。

## 2. 从 Windows 登录容器

在实例列表找到自己的容器，点击「设置密码」，输入两次新密码并确认。再点击同一行的 SSH 图标，复制平台给出的连接命令。每台实例的用户名、地址和端口可能不同，直接使用自己的完整命令，保留用户名中的 `root+vm-` 部分。

**在本地 PowerShell 执行。** 下面仅展示命令格式，把尖括号及其中的内容替换成平台提供的值。

```powershell
ssh -p <端口> <完整用户名>@<主机地址>
```

首次连接时，SSH 会显示服务器主机密钥指纹。与平台或管理员提供的指纹核对一致后，再输入 `yes`。随后输入刚设置的容器密码并按回车。输入密码时屏幕不会显示字符或星号。

看到欢迎信息和类似 `(base) root@容器名:/data#` 的提示符，就进入了远程 Bash。以后可以根据提示符判断当前操作的位置。

| 提示符示例 | 当前所在位置 | 适合执行的操作 |
| --- | --- | --- |
| `PS C:\Users\用户名>` | Windows 本机 | 打包本地仓库、上传文件 |
| `(base) root@容器名:/data#` | 云端容器 | 查看 GPU、检查镜像、准备源码 |
| `(kernvane-env) (base) root@容器名:/data/kernvane#` | 云端容器，已激活虚拟环境 | 安装指定 Torch、验证计算、构建 |

遇到 `Permission denied` 时，核对实例、SSH 完整用户名和本次设置的密码。若看到主机密钥变更或 `bad signature` 警告，即使出现了欢迎界面，也应先请平台确认主机身份和密钥配置，保留原始警告供排查。

## 3. 给原始镜像做一次检查

接下来除特别标明「本地 PowerShell」外，命令都在远程 Bash 里执行。先保持在刚登录时的 base 环境，方便保留一份可对照的记录。

### 3.1 确认 GPU 和磁盘

```bash
cd /data
pwd
uname -m
head -n 3 /etc/os-release
mx-smi
ls -la /data
df -h /data
```

`pwd` 确认工作目录，`uname -m` 和系统信息用于判断安装包架构。`mx-smi` 查看容器能看到的 GPU，`df` 查看磁盘空间。本次输出中的重点如下。

| 检查项 | 本次读数 | 怎么看 |
| --- | --- | --- |
| Attached GPUs | 1 | 容器能看到一张卡 |
| Name / GPU-State | MetaX C550 / Available | 型号和状态符合预期 |
| Memory-Usage | 860 / 65536 MiB | 左边是已用显存，右边是总显存 |
| Kernel Mode Driver Version | 3.100.1 | 记录驱动版本 |
| MACA Version | 3.9.0.31 | 记录 mx-smi 的读数 |
| /data 的 Avail | 186G | 剩余磁盘空间，用于源码、安装包和后续权重 |

显存和磁盘各有用途。磁盘能放下权重，不代表模型运行时的显存也足够。如果这里看不到 GPU，先检查是否登录了分配到 C550 的实例，暂时不用安装 Python 包。

### 3.2 确认镜像自带的 Python 环境

```bash
python --version
conda env list
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
python -m pip list | grep -Ei 'torch|vllm|maca|metax|triton'
```

本次 Python 为 3.12.11，Conda 的 base 位于 `/opt/conda`。Torch 返回 `2.10.0+metax3.9.0.8` 和 `True`，说明原镜像中的 Torch 可以识别 GPU。还可以看到 vLLM 0.30.0 和对应的 vllm_metax 包。把这份结果留下，后面会用同样的方法检查新环境。

### 3.3 找到编译工具

```bash
ls /opt
echo "$MACA_PATH"
which mxcc
which cmake_maca
git --version
```

`mxcc` 是后续编译可能用到的工具。`which` 只在当前终端的 PATH 中查找命令。本次能找到 `/opt/maca/mxgpu_llvm/bin/mxcc`，但 `which cmake_maca` 没有输出。先去安装目录里找。

```bash
find /opt -name cmake_maca 2>/dev/null
```

本次找到 `/opt/maca-3.9.0/tools/cu-bridge/tools/cmake_maca`。把它所在的**目录**加到 PATH 最前面，让后续脚本能直接调用它。如果你的搜索结果不同，请换成实际目录。

```bash
export PATH="/opt/maca-3.9.0/tools/cu-bridge/tools:$PATH"
which cmake_maca
```

第二条命令应打印刚才找到的完整路径。这项设置只对当前终端及它启动的程序有效。若搜索也没有结果，先确认镜像是否包含相应的 MACA 开发工具。

## 4. 把 Kernvane 源码放进容器

下面两条路线选一条。要复现本次电脑上的提交，直接走路线 B。若 `/data/kernvane` 已经是你的工作仓库，跳到 4.3 核对版本即可。

### 4.1 路线 A：容器可以访问 GitHub

在远程 Bash 里运行以下命令，从项目主仓库下载源码。

```bash
cd /data
git clone https://github.com/ccf-ai-infra/kernvane.git
```

出现 `Cloning into 'kernvane'...` 表示 Git 开始尝试获取仓库。等命令结束后再检查结果。本次约 129 秒后出现以下错误。

```text
error: RPC failed; curl 28 Failed to connect to github.com port 443
fatal: expected flush after ref listing
```

这说明当次容器连接 GitHub 超时。后续的 `cd: kernvane: No such file or directory` 是因为克隆没有完成。即使电脑可以访问 GitHub，容器也可能有不同的网络出口。此时可利用已经在电脑上的 Git 仓库。

### 4.2 路线 B：通过 Git bundle 离线传输本地仓库

本次采用这条路线。Git bundle 可以把提交和分支打包成一个文件，容器收到文件后就能从中克隆。以下是按本次目录整理的可重复操作步骤。

**先在 Windows 新开一个 PowerShell 窗口**，保留之前的 SSH 会话。假设电脑上的仓库是 `D:\kernvane`，要上传的是 main 分支。

```powershell
Set-Location D:\kernvane
git status --short
git log -1 --oneline main
git bundle create D:\kernvane.bundle main
git bundle verify D:\kernvane.bundle
```

前两条 Git 命令用来检查本地改动和 main 最新提交。bundle 只包含指定分支可达的提交，未提交的修改不会自动传过去。如果你需要其他分支的工作，先核对分支和提交，打包与克隆时使用同一个分支名。

仍在**本地 PowerShell** 上传文件。将占位符替换成第 2 节同一台实例的 SSH 信息。注意 `scp` 指定端口用大写 `-P`，而 `ssh` 用小写 `-p`。

```powershell
scp -P <端口> D:\kernvane.bundle <完整用户名>@<主机地址>:/data/kernvane.bundle
```

等传输完成，切回**远程 Bash**，检查文件并克隆。如果已有同名源码目录，先查看里面的内容，避免覆盖已有工作。

```bash
cd /data
ls -lh kernvane.bundle
git clone -b main kernvane.bundle kernvane
```

这里显式指定 main，方便从只打包了一个分支的文件恢复。本次传输的 bundle 约 67 MiB。克隆完成后，远程容器中会多出 `/data/kernvane` 目录。

### 4.3 核对实际拿到的版本

```bash
cd /data/kernvane
git log -1 --oneline
git status --short
git remote -v
```

本次提交是 `da11b22 docs: replace start-here with Qwen4 single-GPU guide`。用本地 main 的提交号与远程结果对照，可以确认代码是否传对。直接从 GitHub 克隆的读者可能拿到更新的提交，后面的版本要求以自己的构建计划为准。

从 bundle 克隆时，`origin` 通常指向这个本地文件。即使看到 `origin/main`，也不能据此判断自己的代码与 GitHub 上最新的 main 同步。稍后如果要更新源码，需要另行传入更新或配置可访问的远端。

## 5. 先读构建计划，再决定安装哪个 Torch

在项目根目录运行下面的命令，查看这份代码打算构建哪些组件、采用什么版本、默认选择哪个运行环境。

```bash
cd /data/kernvane
python tools/kernvane.py plan
```

`plan` 输出的是项目的构建计划。第 3 节查到的是容器实际安装的软件。把两份结果放在一起，才能看出需要调整什么。执行 `plan` 本身不会安装 Torch，也不会开始编译。

| 字段 | 本次结果 | 对下一步的影响 |
| --- | --- | --- |
| checkout | da11b22… | 记录复现所用的源码提交 |
| lock.engine.ref | v0.33.0 | 当前仓库使用的 vLLM 上游基线 |
| provider | precompiled | 本次默认选用预编译提供方式，仍需按项目流程构建安装包 |
| lock.build.python | 3.11、3.12 | 可以继续用现有 Python 3.12 |
| runtime.status | validated | 项目标记为已验证的默认运行时，这个标记描述项目配置 |
| runtime.torch | 2.13.0+metax3.10.1.3 | 后面要精确安装的 Torch 版本 |

**为什么看到 `engine_pristine: false`？** 在这份源码的 `tools/kernvane.py` 中，脚本把当前引擎目录的 Git 树标识与项目锁定的上游引擎树标识做比较。本次两者分别以 `e3277a` 和 `d727ca` 开头，因此结果是 false。可以把它理解为项目里的引擎内容与上游基线有差异。上游基线由项目维护者记录，你从电脑传入的仓库已经带有这些信息。这个字段无法判断你的 fork 落后多少，也不能证明你改坏了代码。

### 本次第一次构建为什么停下来了

构建的作用是把源码加工成后续可以安装的 Python wheel 包。生成安装包之后还需要安装和启动服务。第一次尝试在 base 环境中执行了以下命令。已经看出版本不匹配的读者可以直接进入第 6 节。

```bash
python tools/kernvane.py build --output /data/kernvane-wheels --jobs 2
```

脚本在检查环境时给出了以下提示。

```text
kernvane: Prepare the pinned MetaX runtime: torch==2.13.0+metax3.10.1.3.
```

这里的 pinned 表示项目锁定了具体版本。原镜像安装的是 `2.10.0+metax3.9.0.8`。计划里虽然还有一个标为 dev 的 Torch 2.10 选项，但它要求 `2.10.0+metax3.10.2.6`，同样与原镜像不同。仅比较 2.10 这几个数字会漏掉沐曦适配版本的差异。

本次选择保留系统 MACA SDK 和原有 base，在新的 Python 环境中安装默认要求的 Torch。这样无需修改版本检查，也能随时切回原镜像的 Python 环境做对照。

## 6. 在独立环境里安装指定版 PyTorch

### 6.1 查软件源有没有对应版本

以下命令只查询候选版本。即使刚才连接 GitHub 超时，也值得单独测试沐曦软件源。

```bash
python -m pip index versions torch \
  --index-url https://repos.metax-tech.com/r/maca-pypi/simple \
  --timeout 10 --retries 0
```

在输出的 `Available versions` 中查找完整的 `2.13.0+metax3.10.1.3`。本次可以找到该版本，说明可以直接在云端获取对应安装包。`INSTALLED` 表示当前已安装版本，`LATEST` 表示索引中可见的最新版本。这里按项目要求选择，忽略最新版提示。

### 6.2 创建并激活虚拟环境

首次执行下面的第一行创建环境。之后重新登录只要执行激活命令即可。

```bash
python -m venv /data/kernvane-env
source /data/kernvane-env/bin/activate
python -c "import sys; print(sys.executable)"
python -m pip --version
```

检查解释器路径是否为 `/data/kernvane-env/bin/python`，以及 pip 路径是否位于 `/data/kernvane-env` 下。即使提示符仍显示 `(base)`，也可以通过这两项判断接下来安装到哪里。路径不对时先重新激活，确认后再继续。

虚拟环境隔离了 Python 包，但仍然使用这台容器的 GPU、驱动和可见的系统工具。因此，在这里更换 Torch 后，系统里的 `/opt/maca-3.9.0` 仍然存在。

### 6.3 安装与计划一致的完整版本

```bash
python -m pip install \
  'torch==2.13.0+metax3.10.1.3' \
  --index-url https://repos.metax-tech.com/r/maca-pypi/simple
```

`python -m pip` 使用当前 Python 对应的 pip。`==` 后的版本号包含完整的沐曦构建标识。本次下载的是约 866.4 MB 的 `cp312-cp312-linux_x86_64.whl`，与容器的 Python 3.12 和 x86_64 架构对应。主包下载到 100% 后，pip 还会继续下载依赖，等到出现 `Successfully installed` 且列表中包含目标 Torch 再继续。

## 7. 让 C550 实际做一次计算

安装完成后，依次验证 Python 能否导入 Torch、能否识别 GPU，以及能否在 GPU 上完成一次矩阵乘法。将下面整段复制到同一个远程终端，包括最后单独一行的 `PY`。

```bash
python - <<'PY'
import torch

print("Torch:", torch.__version__)
print("GPU available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    a = torch.randn(1024, 1024, device="cuda")
    b = a @ a
    torch.cuda.synchronize()
    print("Matmul OK:", b.shape)
PY
```

这里沿用沐曦适配版 Torch 提供的 `torch.cuda` 接口。`device="cuda"` 让张量在 GPU 上创建，`a @ a` 计算两个矩阵的乘积，`synchronize()` 等待 GPU 完成已经提交的计算。实际设备看 `GPU:` 一行。

本次实测输出如下，警告另列在下方。

```text
Torch: 2.13.0+metax3.10.1.3
GPU available: True
GPU: MetaX C550
Matmul OK: torch.Size([1024, 1024])
```

如果版本仍然是 2.10，回到第 6.2 节检查解释器路径。如果 GPU 返回 False，后面的计算会被跳过，此时先对照第 3 节的 `mx-smi` 和原环境结果。若导入时报缺少动态库，保留完整报错和缺失的库名，进一步核对运行时依赖。

本次还出现了两条警告。

- `No module named 'numpy'` 表示新环境没有 NumPy。下一节会补装。
- `Could not find flash_attn package installed` 表示当前环境未找到 Flash Attention。原镜像里的包对应旧版 Torch。先记录这个差异，后续按项目需求核对适配包，再验证注意力算子。

**到这里已实测通过。** 我们确认了指定 Torch 在这台保留 MACA 3.9 的容器中能识别 C550，并完成上述计算。这里只查看了输出形状，没有对照数值精度，也没有测试注意力算子、完整模型或推理性能。

## 8. 下一步准备重新构建（结果待确认）

以下是当前准备执行的步骤。若终端还在下载依赖，等本次安装结束即可，不需要重复启动。先在虚拟环境中补装 NumPy、Python 打包工具和常见构建工具。这是本次尝试的准备项，完整依赖清单仍需通过构建确认。

```bash
python -m pip install numpy packaging wheel ninja cmake
```

安装成功后可以再次运行第 7 节，查看 NumPy 警告是否消失。然后在同一环境中重新尝试构建。

```bash
cd /data/kernvane
which cmake_maca
python -c "import sys, torch; print(sys.executable); print(torch.__version__)"
set -o pipefail
python tools/kernvane.py build \
  --output /data/kernvane-wheels \
  --jobs 2 2>&1 | tee /data/kernvane-build.log
```

- `--output` 指定构建产物目录。后续安装时要用这里生成的文件。
- `--jobs 2` 请求以两个并行任务构建，先控制编译资源占用。
- `2>&1` 合并正常输出和错误信息。`tee` 一边在屏幕上显示，一边记录到文件。再次使用同名日志会覆盖上次内容，需要比较时请换一个文件名。
- `set -o pipefail` 让 Bash 能反映管道中构建命令的失败，避免只看到日志保存成功。

命令结束后，立即在同一终端运行第一行获取刚才的退出状态，再查看日志末尾和产物目录。

```bash
echo "$?"
tail -n 40 /data/kernvane-build.log
ls -lh /data/kernvane-wheels
```

退出状态为 0、日志显示完成，并且能找到本次生成的预期 wheel 文件，才有依据记录构建成功。若再次出现 Torch 版本提示，优先复查解释器路径和版本。若出现新的编译错误，保留首次报错附近的内容，便于判断缺少的是 Python 包、编译工具还是系统库。

## 附录：下次登录后从哪里继续

如果只是断开 SSH 后重新连接同一个容器，可以先恢复当前终端的环境。已经创建好的虚拟环境不需要重复创建。

```bash
cd /data/kernvane
source /data/kernvane-env/bin/activate
export PATH="/opt/maca-3.9.0/tools/cu-bridge/tools:$PATH"
which cmake_maca
python -c "import sys, torch; print(sys.executable); print(torch.__version__); print(torch.cuda.is_available())"
```

预期看到虚拟环境里的 Python、`2.13.0+metax3.10.1.3` 和 `True`。如果之前启动过构建，先查看日志与进程，确认原任务是否还在运行，再决定是否重试。要回到原来的 Python 环境，在激活虚拟环境的终端执行 `deactivate` 即可。

| 位置 | 用途 |
| --- | --- |
| Windows 上的 `D:\kernvane` | 本地代码仓库 |
| 容器里的 `/data/kernvane.bundle` | 从电脑上传的离线仓库包 |
| `/data/kernvane` | 运行项目命令的源码目录 |
| `/data/kernvane-env` | 本次新建的 Python 虚拟环境 |
| `/data/kernvane-wheels` | 计划存放构建产物的目录 |
| `/data/kernvane-build.log` | 使用第 8 节命令后生成的构建日志 |

平台操作可参考[模力方舟容器指南](https://moark.com/docs/compute/container)。软件包可从[沐曦开发者社区](https://developer.metax-tech.com/softnova)查询。复现时建议同时记录源码提交、镜像菜单、驱动读数和 Torch 完整版本，便于比较不同机器上的结果。
