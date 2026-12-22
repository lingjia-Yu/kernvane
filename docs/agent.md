# 06 · 接入 Agent

[入门目录](../README.md) · [调用 API](first-request.md)

沿用上一页的 `BASE` 和 `MODEL`。服务端须支持聊天模板与工具调用。Qwen4 示例使用 `qwen3_coder`，Sage 使用 `glm47`。如果你已有兼容 OpenAI Chat Completions 的 Agent 客户端，将 API 根地址设为 `$BASE/v1`，模型填 `$MODEL` 的实际值，鉴权按服务配置填写。

## 让模型查询一个本地工单

这个示例只用 Python 标准库。模型提出工具调用，客户端查一张本地表，再把结果送回模型。测试数据是虚构的，不会访问外部工单系统。

```bash
python - <<'PY'
import json, os, urllib.request

url = os.environ["BASE"].rstrip("/") + "/v1/chat/completions"
messages = [{"role": "user", "content": "请调用 lookup 查询 KV-7 的状态并用一句话回答。"}]
tools = [{"type": "function", "function": {
    "name": "lookup", "description": "查询工单状态",
    "parameters": {"type": "object", "properties": {"id": {"type": "string"}},
                   "required": ["id"]}
}}]

def chat(choice):
    payload = dict(model=os.environ["MODEL"], messages=messages, tools=tools,
                   tool_choice=choice, max_tokens=512, temperature=0)
    req = urllib.request.Request(url, json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.load(resp)["choices"][0]["message"]

reply = chat("auto")
calls = reply.get("tool_calls") or []
if len(calls) != 1 or calls[0]["function"]["name"] != "lookup":
    raise SystemExit("Expected one lookup call. Check the parser and template.")
call = calls[0]
ticket = json.loads(call["function"]["arguments"])["id"]
if ticket != "KV-7":
    raise SystemExit("Unexpected ticket")
messages.append({"role": "assistant", "content": reply.get("content") or "",
                 "tool_calls": calls})
messages.append({"role": "tool", "tool_call_id": call["id"],
                 "content": json.dumps({"id": ticket, "status": "待复核"})})
print(ticket, chat("none")["content"])
PY
```

**通过条件** · 终端显示 KV-7，回答包含“待复核”。工具参数由客户端校验，客户端只处理指定工单。若只有文本回复，检查服务是否启用了自动工具选择和正确的解析器。

**下一步** · [07 测量性能](benchmark.md) · [08 排查问题](troubleshooting.md)
