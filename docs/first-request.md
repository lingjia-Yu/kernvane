# 05 · 调用 API

[入门目录](../README.md) · [自己部署 Qwen4](qwen4-start.md) · [复现 Sage 服务](sage-release.md)

你只需要一个已经运行的服务和 curl。下面在服务所在的 Linux 机器上操作。示例使用本机回环地址，远程开发时请在远程终端运行。

## 1. 确认服务和模型名

```bash
export BASE=http://127.0.0.1:18000  # Sage 使用 8100
curl -fsS --max-time 10 -o /dev/null -w '%{http_code}\n' "$BASE/health"
curl -fsS --max-time 10 "$BASE/v1/models"
```

第一条返回 **200** 后，查看第二条 JSON 里 `data` 数组中的 `id`。它是 API 使用的模型名。下表对应本指南的两个示例，已有服务请按实际返回值调整。

| 服务 | BASE 端口 | 模型名 |
| --- | --- | --- |
| Qwen4 试跑 | 18000 | qwen4-35b-a3b |
| Sage 发布配置 | 8100 | sage21-w8a8 |

## 2. 让模型续写一句话

```bash
export MODEL=qwen4-35b-a3b  # Sage 使用 sage21-w8a8
curl -fsS --max-time 120 "$BASE/v1/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL\",\"prompt\":\"The capital of France is\",\"max_tokens\":16,\"temperature\":0}"
```

检查 `choices[0].text` 和 `usage.completion_tokens`。收到非空文本且生成 token 数大于零，说明请求走通了。再换一句提示词，确认输出随输入变化。这一步仅检查接口连通和基本生成。

后续示例会读取刚才导出的 `BASE` 和 `MODEL`。保持服务运行，继续使用当前客户端终端。

**下一步** · [06 接入 Agent](agent.md) · [07 测量性能](benchmark.md) · [08 排查与关闭服务](troubleshooting.md)
