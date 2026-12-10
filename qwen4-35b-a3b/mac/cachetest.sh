#!/bin/bash
# Compare prompt-cache settings with the multi-turn agent test (bench.py tests 11-12).
# Restarts the server once per config, then stops it at the end. Takes about 20 minutes.
# Usage: ./cachetest.sh            (all configs)
#        ./cachetest.sh new mtp0   (only the named ones)
cd "$(dirname "$0")"
[ -z "$PORT" ] && [ -f .env ] && PORT=$(sed -n 's/^PORT=\([0-9]*\).*/\1/p' .env)
export PORT=${PORT:-8081}
TS=$(date +%Y%m%d-%H%M%S)
OUT=logs/cachetest_$TS
mkdir -p "$OUT"

# name | environment for start.sh
CONFIGS=(
  "new|"                           # start.sh defaults (llama.cpp's own cache defaults)
  "step1024|CKPT_STEP=1024 CKPT_N=16"
  "step256|CKPT_STEP=256 CKPT_N=32"
  "mtp0|MTP=0"                     # without MTP
  "novis|VISION=0"                 # without the image encoder
)
WANT=" $* "

wait_ready() {
  python3 - <<'PY'
import os, time, urllib.request
url = f"http://127.0.0.1:{os.environ['PORT']}/health"
for _ in range(120):
    try:
        if urllib.request.urlopen(url, timeout=2).status == 200:
            raise SystemExit(0)
    except SystemExit: raise
    except Exception: pass
    time.sleep(1)
raise SystemExit("server did not become ready")
PY
}

for c in "${CONFIGS[@]}"; do
  name=${c%%|*}; envs=${c#*|}
  [ -n "$*" ] && [[ "$WANT" != *" $name "* ]] && continue
  echo "=== $name ${envs:-(start.sh defaults)}"
  ./stop.sh >/dev/null
  env $envs nohup ./start.sh > "$OUT/server_$name.log" 2>&1 &
  wait_ready || { echo "start failed, see $OUT/server_$name.log"; continue; }
  BENCH_LOG="$OUT/agent_$name.json" python3 bench.py agent | tee "$OUT/agent_$name.txt"
  if [ "$name" = new ]; then
    echo "--- speed check with new cache settings (tests 3 4 10)"
    BENCH_LOG="$OUT/speed_$name.json" python3 bench.py 3 4 10 | tee "$OUT/speed_$name.txt"
  fi
done
./stop.sh
echo "results in $OUT"
