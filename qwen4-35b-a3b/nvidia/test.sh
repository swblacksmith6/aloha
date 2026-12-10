#!/bin/bash
# Smoke-test the Qwen4 server on the NVIDIA host: health, model list, plain chat, tool call.
#   ./test.sh
#   BASE=http://a100-host:8081/v1 API_KEY=... ./test.sh     (from another machine)
cd "$(dirname "$0")"
[ -f .env ] && set -a && . ./.env && set +a
BASE=${BASE:-http://127.0.0.1:${PORT:-8081}/v1}
KEY=${API_KEY:-sk-local}
H=(-H "Content-Type: application/json" -H "Authorization: Bearer $KEY")
FAIL=0

echo "== /health"
code=$(curl -s -o /dev/null -w '%{http_code}' "${BASE%/v1}/health")
echo "HTTP $code"; [ "$code" = 200 ] || { echo "server not ready (start it with ./start.sh up)"; exit 1; }

echo; echo "== /v1/models"
curl -s "${H[@]}" "$BASE/models"; echo

echo; echo "== chat"
out=$(curl -s "${H[@]}" "$BASE/chat/completions" -d '{
  "model": "qwen4-35b-a3b", "max_tokens": 200,
  "chat_template_kwargs": {"enable_thinking": false},
  "messages": [{"role": "user", "content": "Reply with exactly these words: green apples are crunchy"}]
}')
echo "$out"
echo "$out" | grep -qi "green apples are crunchy" && echo "-> OK" || { echo "-> unexpected reply"; FAIL=1; }

echo; echo "== tool call"
out=$(curl -s "${H[@]}" "$BASE/chat/completions" -d '{
  "model": "qwen4-35b-a3b", "max_tokens": 1024,
  "messages": [{"role": "user", "content": "What is the weather in Paris right now? Use the tool."}],
  "tools": [{"type": "function", "function": {
    "name": "get_weather", "description": "Get current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
}')
echo "$out"
echo "$out" | grep -q '"get_weather"' && echo "-> OK" || { echo "-> no get_weather tool call"; FAIL=1; }

echo
[ $FAIL = 0 ] && echo "all checks passed" || echo "some checks failed"
exit $FAIL
