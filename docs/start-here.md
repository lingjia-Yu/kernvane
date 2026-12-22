# 初学者 · 看懂第一次推理

[返回角色导航](../README.md) · [发布说明](https://github.com/ccf-ai-infra/kernvane/releases/tag/v0.33.0-kernvane.1)

**没有沐曦 GPU 也可以完成这一页。** 假设你给编程助手发了一份文件，请它改一个函数。为什么有时等很久才出现第一个字，之后却输出得很快？

## 跟着请求走一遍

| 阶段 | 这次请求发生了什么 | 观察什么 |
| --- | --- | --- |
| Prefill | 模型先读入文件和指令，计算后续生成要用的键和值 | 从发送到收到首个 token 的时间（TTFT），还包含排队等开销 |
| Decode | 模型利用已保存的 KV cache 逐步生成修改后的代码 | 首个 token 之后，平均每个输出 token 耗时（TPOT） |
| 再次提问 | 如果第二次请求开头完全相同，服务可能复用缓存的前缀 | 命中多少 token，TTFT 是否下降 |

在 [v0.33.0-kernvane.1](https://github.com/ccf-ai-infra/kernvane/releases/tag/v0.33.0-kernvane.1) 的表格里找到 **636 tok/s**。这是 Sage-S2.1-Flash-W8A8 在 8 张 C550 上、512K 上下文、单并发的峰值生成速度。用 1000 ÷ 636 得到约 1.57 毫秒，对应表里的 TPOT。它无法告诉你用户要等多久才看到第一个字。

## 动手查看启动计划

在装有 Git、Python 3.11 或 3.12 的 Linux 终端执行。已有仓库的读者也可以单独克隆，保留原工作目录。

```bash
git clone --branch v0.33.0-kernvane.1 --depth 1 https://github.com/ccf-ai-infra/kernvane.git kernvane-release
cd kernvane-release
git rev-parse --short=7 HEAD
python -m venv ../kv-reader
../kv-reader/bin/python -m pip install regex packaging
../kv-reader/bin/python tools/kernvane.py serve --dry-run \
  --model /example/Sage-S2.1-Flash-W8A8 --profile sage21-agent-tp8-fast
```

提交号应以 `f7ccfbb` 开头。找到输出中的 `profile`、`env_overrides` 和 `vllm_cmd`。把命令里的 `-fast` 去掉，再看一次推测解码的配置。这里的模型路径只是示例，预览不会加载权重。后续构建请使用 MetaX 环境。

> 可以请代码 Agent 帮忙读配置  
> “阅读 tools/kernvane.py 和 docs/developing/serve_profiles.md，逐项解释两个 profile 的差异，列出源码依据。只读文件，不启动服务，不输出环境变量或本机路径。”

**下一步** · 有现成服务就[发送一次请求](first-request.md)，拿到权重和设备后再[尝试 Qwen4](qwen4-start.md)。
