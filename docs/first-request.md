# 应用开发者 · 发出第一条请求

[返回角色导航](../README.md) · [自己部署 Qwen4](qwen4-start.md) · [复现 Sage 服务](sage-release.md)

你只需要一个已经运行的服务和 curl。下面在服务所在的 Linux 机器上操作。示例使用本机回环地址，远程开发时请在远程终端运行。

## 1. 确认服务和模型名

```bash
BASE=http://127.0.0.1:18000
curl -fsS --max-time 10 -o /dev/null -w '%{http_code}\n' "$BASE/health"
curl -fsS --max-time 10 "$BASE/v1/models"
```

第一条返回 **200** 后，查看第二条 JSON 里 `data` 数组中的 `id`。它是 API 使用的模型名。下表对应本指南的两个示例，已有服务请按实际返回值调整。

| 服务 | BASE 端口 | 模型名 |
| --- | --- | --- |
| Qwen4 试跑 | 18000 | qwen4-local |
| Sage 发布配置 | 8100 | sage21-w8a8 |

## 2. 让模型续写一句话

```bash
MODEL=qwen4-local
curl -fsS --max-time 120 "$BASE/v1/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL\",\"prompt\":\"The capital of France is\",\"max_tokens\":16,\"temperature\":0}"
```

检查 `choices[0].text` 和 `usage.completion_tokens`。收到非空文本且生成 token 数大于零，说明请求走通了。再换一句提示词，确认输出随输入变化。这一步仅检查接口连通和基本生成。

## 3. 从第一个失败点排查

| 现象 | 先检查 |
| --- | --- |
| 连接被拒绝 | 是否在同一台机器、同一容器网络内，端口是否与启动日志一致 |
| 健康检查未通过 | 查看服务端首次报错，确认权重和缓存初始化完成 |
| 找不到模型 | 重新读取该端口的模型列表，使用返回的完整 id |
| HTTP 401 | 按服务提供方的鉴权方式接入，分享日志前移除凭据 |

使用共享服务时无需关闭它。自己启动的服务请回到原终端按 Ctrl+C，等待退出后用 `mx-smi` 确认显存释放。
