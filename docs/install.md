# 03 · 构建与安装

[入门目录](../README.md) · [准备环境](setup.md) · [完整构建说明](developing/kernvane_stack.md)

**已有配套镜像** · 进入与已安装 wheel 对应的源码目录，直接做最后的版本检查。两个案例使用独立环境和输出目录。

## 选择源码

**Sage** 使用发布标签。已在第 01 步克隆的读者进入已有目录即可，无需激活预览用的 kv-reader 环境。

```bash
git clone --branch v0.33.0-kernvane.1 --depth 1 https://github.com/ccf-ai-infra/kernvane.git kernvane-release
cd kernvane-release
git rev-parse --short=7 HEAD
```

**Qwen4** 进入与 #72 匹配的工作目录。先确认 [Qwen4 前置条件](qwen4-start.md)。本 fork 的 [运行时清单](../kernvane.lock.json) 未列出 #72 的 Torch 版本。缺少配套源码和镜像时，先向实验维护者确认提交号、补丁及镜像版本，勿直接套用 Sage 的构建产物。

## 从源码构建

以下采用默认预编译 provider。先按[构建依赖](../requirements/build.txt)准备环境，确保镜像提供匹配的 mcoplib。需要源码 provider 时按完整构建说明同步调整 build 和 serve。

```bash
git status --short
python tools/kernvane.py plan
```

使用干净的工作区，确认 plan 给出的 runtime、provider 和提交符合选择。若运行时不匹配，停在这里。输出目录必须在仓库外且为空。

```bash
WHEELS=$(mktemp -d ../kv-wheels.XXXXXX)
python tools/kernvane.py build --output "$WHEELS" --jobs 2 &&
  python -m pip install --no-index --no-deps "$WHEELS"/*.whl
```

## 验证安装

```bash
git rev-parse --short=12 HEAD
python -m pip show vllm vllm-metax kernvane-kernels
python -m pip check
```

三个版本应带有相同的提交标记并与源码一致，pip check 应无依赖冲突。出现问题先看[排查指南](troubleshooting.md)。

**下一步** · 选择 [04A 单卡 Qwen4](qwen4-start.md) 或 [04B 八卡 Sage](sage-release.md)。
