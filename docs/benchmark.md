# 07 · 测量性能

[入门目录](../README.md) · [调用 API](first-request.md) · [完整压测流程](developing/production_serving_benchmark.md)

## 先测一条请求需要多久

只在获准的独占测试实例上执行。沿用第 05 步的客户端环境。下面先预热一次，再串行发送五次相同请求，记录客户端收到完整回复所用的时间和实际输出长度。

```bash
python - <<'PY'
import json, os, statistics, time, urllib.request
url = os.environ["BASE"].rstrip("/") + "/v1/completions"
data = dict(model=os.environ["MODEL"], prompt="List ten cities in Europe:",
            max_tokens=32, temperature=0, stream=False)
times = []
for i in range(6):
    req = urllib.request.Request(url, json.dumps(data).encode(),
                                 {"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        result = json.load(resp)
    elapsed = time.perf_counter() - start
    n = result["usage"]["completion_tokens"]
    if not n:
        raise SystemExit("No output tokens")
    if i:
        times.append(elapsed)
        print(i, n, "tokens", round(elapsed * 1000, 1), "ms")
print("Median end-to-end (ms):", round(statistics.median(times) * 1000, 1))
PY
```

重复输入可能命中缓存。这里测的是端到端耗时。要测首 token 延迟（TTFT），需用流式请求记录收到第一个有效输出 token 的时间。生成多于一个 token 时，可用首个到最后一个 token 的时间差除以输出 token 数减一，估算 TPOT。

## 如何对照上游数据

| 来源 | 测试条件 | 上游报告值 |
| --- | --- | --- |
| [Qwen4 #72](https://github.com/ccf-ai-infra/kernvane/issues/72) | 单卡、单并发、489K 原始文本、冷 Prefill | TTFT 28.99 s，16,863 tok/s |
| [Sage Release](https://github.com/ccf-ai-infra/kernvane/releases/tag/v0.33.0-kernvane.1) | 八卡 TP8、512K、4096 分块、冷 Prefill | 45.85 s，11,364 tok/s |

两行的模型、卡数、输入和精度均不同，不能用来给两种部署排序。要判断一项优化是否有效，在同一个模型上固定权重、输入 token、并发、输出预算和初始缓存，每次只改一个参数。用服务端统计确认冷请求的缓存命中为零，分别记录热请求结果。

| 提交与环境 | 模型与卡数 | 输入 / 输出 token | 并发与缓存 | 中位耗时 | 错误数 |
| --- | --- | --- | --- | --- | --- |
| 待填写 | — | — | — | — | — |

**下一步** · [08 排查问题与关闭服务](troubleshooting.md)
