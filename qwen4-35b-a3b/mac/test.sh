#!/bin/bash
# Smoke-test the local llama-server: model list, plain chat, tool call.
cd "$(dirname "$0")"
[ -z "$PORT" ] && [ -f .env ] && PORT=$(sed -n 's/^PORT=\([0-9]*\).*/\1/p' .env)
BASE=${BASE:-http://127.0.0.1:${PORT:-8081}/v1}
H=(-H "Content-Type: application/json" -H "Authorization: Bearer sk-local")

echo "== /v1/models"
curl -s "$BASE/models"; echo

echo; echo "== chat"
curl -s "${H[@]}" "$BASE/chat/completions" -d '{
  "model": "qwen4-35b-a3b", "max_tokens": 200,
  "chat_template_kwargs": {"enable_thinking": false},
  "messages": [{"role": "user", "content": "Reply with exactly: hello from qwen4"}]
}'; echo

echo; echo "== tool call"
curl -s "${H[@]}" "$BASE/chat/completions" -d '{
  "model": "qwen4-35b-a3b", "max_tokens": 1024,
  "messages": [{"role": "user", "content": "What is the weather in Paris right now? Use the tool."}],
  "tools": [{"type": "function", "function": {
    "name": "get_weather", "description": "Get current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
}'; echo
