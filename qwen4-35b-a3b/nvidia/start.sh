#!/bin/bash
# Start or stop the Qwen4 35B-A3B server container on the NVIDIA host.
#
#   ./start.sh up         start in the background and wait until it is ready
#   ./start.sh down       stop and free all GPU memory
#   ./start.sh restart    down + up (after changing .env)
#   ./start.sh status     container state and health
#   ./start.sh logs       follow the server log (Ctrl+C to stop following)
#
# Settings come from .env (copy .env.example). Any can be overridden inline:
#   MTP=0 ./start.sh restart          ENGINE=vllm ./start.sh up          CTX=32768 ./start.sh up
set -e
cd "$(dirname "$0")"
# Inline variables win over .env.
if [ -f .env ]; then
  while IFS='=' read -r k v; do
    [[ $k =~ ^[A-Z_][A-Z0-9_]*$ ]] || continue
    v=${v%%#*}; v=${v%"${v##*[![:space:]]}"}
    [ -z "${!k+x}" ] && export "$k=$v"
  done < .env
fi
ENGINE=${ENGINE:-llamacpp}
if [ "${1:-}" = up ] || [ "${1:-}" = restart ]; then
  case "${API_KEY:-}" in
    ""|sk-local|change-me*) echo "set API_KEY in .env to a long random string (openssl rand -hex 24)"; exit 1 ;;
  esac
fi
export API_KEY=${API_KEY:-unset}   # down/status/logs do not need the real key
PORT=${PORT:-8081}
case "$ENGINE" in
  llamacpp)
    FILE=docker-compose.yml; NAME=qwen4; TIMEOUT=${TIMEOUT:-300}
    if [ "${MTP:-1}" = 0 ]; then export SPEC_ARGS=""
    else export SPEC_ARGS="--spec-type draft-mtp --spec-draft-n-max ${MTP_N:-2}"; fi
    if [ "${VISION:-1}" = 0 ]; then export VISION_ARGS=""
    else export VISION_ARGS="--mmproj /models/${MMPROJ:-mmproj-F16.gguf}"; fi
    ;;
  vllm)
    FILE=docker-compose.vllm.yml; NAME=qwen4-vllm; TIMEOUT=${TIMEOUT:-1800}
    if [ "${MTP:-1}" = 0 ]; then export VLLM_SPEC_ARGS=""
    else export VLLM_SPEC_ARGS="--speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_N:-3},\"index_share_for_mtp_iteration\":true}'"; fi
    if [ "${VISION:-1}" = 0 ]; then export VLLM_VISION_ARGS="--limit-mm-per-prompt '{\"image\":0,\"video\":0}'"
    else export VLLM_VISION_ARGS=""; fi
    ;;
  *) echo "ENGINE must be llamacpp or vllm"; exit 1 ;;
esac
DC=(docker compose -f "$FILE")

wait_ready() {
  echo -n "waiting for http://localhost:$PORT/health (up to ${TIMEOUT}s)"
  local t=0
  while [ $t -lt "$TIMEOUT" ]; do
    if [ "$(curl -s -o /dev/null -w '%{http_code}' "http://localhost:$PORT/health")" = 200 ]; then
      echo; echo "ready after ${t}s: base URL http://localhost:$PORT/v1, model qwen4-35b-a3b"
      return 0
    fi
    if [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" != true ]; then
      echo; echo "container stopped; last log lines:"; docker logs --tail 40 "$NAME" 2>&1; return 1
    fi
    sleep 5; t=$((t + 5)); echo -n "."
  done
  echo; echo "not ready after ${TIMEOUT}s; check ./start.sh logs"; return 1
}

case "${1:-}" in
  up)
    nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader -i "${GPU:-0}" || true
    echo "engine: $ENGINE | ctx ${CTX:-default} | MTP ${MTP:-1} | vision ${VISION:-1}"
    "${DC[@]}" up -d
    wait_ready
    ;;
  down)
    "${DC[@]}" down
    echo "stopped; GPU memory released"
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader -i "${GPU:-0}" || true
    ;;
  restart)
    "${DC[@]}" down
    "$0" up
    ;;
  status)
    "${DC[@]}" ps
    echo -n "health: "; curl -s -o /dev/null -w '%{http_code}\n' "http://localhost:$PORT/health" || echo "no answer"
    ;;
  logs)
    "${DC[@]}" logs -f --tail 100
    ;;
  *)
    sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
    ;;
esac
