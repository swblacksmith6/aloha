#!/bin/bash
# System profiler for local LLM runs on Apple silicon. Writes one CSV row per interval.
#
#   ./profile.sh                          sample until Ctrl+C
#   ./profile.sh python3 bench.py         sample while the command runs, then stop
#   POWER=1 ./profile.sh python3 bench.py also log CPU/GPU power and thermal pressure
#                                         (uses powermetrics, asks for your sudo password)
#   INTERVAL=0.5 ./profile.sh ...         sample every 0.5 s (default 1)
#
# Output in logs/: profile_<time>.csv, plus bench_<time>.json and bench_<time>.txt
# when bench.py is the command. Columns:
#   epoch, cpu_user/sys/idle (%), gpu_util (%), gpu_mem_gb (GPU-allocated system memory),
#   mem_wired/active/inactive/compressed/free_gb, mem_free_pct (macOS memory_pressure),
#   swap_used_mb, llama_cpu (% of one core), llama_rss_gb,
#   cpu_power_w, gpu_power_w, total_power_w, thermal (POWER=1 only)
set -u
cd "$(dirname "$0")"
INTERVAL=${INTERVAL:-1}
TS=$(date +%Y%m%d-%H%M%S)
mkdir -p logs
OUT=logs/profile_$TS.csv
TMP=$(mktemp -d)
PAGE=$(sysctl -n hw.pagesize)
GB=1073741824

cleanup() {
  trap - EXIT INT TERM
  { pkill -P $$; wait; } 2>/dev/null
  [ "${POWER:-0}" = 1 ] && sudo -n pkill -f "powermetrics -i" 2>/dev/null
  rm -rf "$TMP"
  echo
  echo "profile log: $OUT ($(($(wc -l < "$OUT") - 1)) samples)"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# Background feeders: per-second CPU totals, and optionally powermetrics.
top -l 0 -s 1 -n 0 2>/dev/null | grep --line-buffered "CPU usage" > "$TMP/cpu" &
if [ "${POWER:-0}" = 1 ]; then
  sudo -v || exit 1
  sudo powermetrics -i 1000 --samplers cpu_power,gpu_power,thermal > "$TMP/pm" 2>/dev/null &
fi

echo "epoch,cpu_user,cpu_sys,cpu_idle,gpu_util,gpu_mem_gb,mem_wired_gb,mem_active_gb,mem_inactive_gb,mem_compressed_gb,mem_free_gb,mem_free_pct,swap_used_mb,llama_cpu,llama_rss_gb,cpu_power_w,gpu_power_w,total_power_w,thermal" > "$OUT"

sample() {
  local now cpu gpu vm swap mfp llama pw
  now=$(perl -MTime::HiRes=time -e 'printf "%.3f", time')
  cpu=$(tail -1 "$TMP/cpu" 2>/dev/null | awk '{gsub("%",""); print $3","$5","$7}')
  [ -z "$cpu" ] && cpu=",,"
  gpu=$(ioreg -r -d 1 -w 0 -c IOAccelerator | awk -v gb=$GB '
    match($0, /"Device Utilization %"=[0-9]+/) { u = substr($0, RSTART, RLENGTH); sub(/.*=/, "", u) }
    match($0, /"In use system memory"=[0-9]+/) { m = substr($0, RSTART, RLENGTH); sub(/.*=/, "", m) }
    END { printf "%s,%.2f", u, m / gb }')
  vm=$(vm_stat | awk -v p=$PAGE -v gb=$GB '
    /Pages free/ {f=$3} /Pages speculative/ {s=$3} /Pages active/ {a=$3} /Pages inactive/ {i=$3}
    /Pages wired down/ {w=$4} /occupied by compressor/ {c=$5}
    END { printf "%.2f,%.2f,%.2f,%.2f,%.2f", w*p/gb, a*p/gb, i*p/gb, c*p/gb, (f+s)*p/gb }')
  mfp=$(memory_pressure -Q 2>/dev/null | awk -F': ' '/percentage/ {gsub("%","",$2); print $2}')
  swap=$(sysctl -n vm.swapusage | awk '{v=$6; sub("M","",v); print v}')
  llama=$(ps -A -o %cpu=,rss=,comm= | awk '/llama-server/ {c+=$1; r+=$2} END {printf "%.1f,%.2f", c, r/1048576}')
  pw=",,,"
  if [ -s "$TMP/pm" ]; then
    pw=$(tail -60 "$TMP/pm" | awk '
      /^CPU Power:/ {c=$3/1000} /^GPU Power:/ {g=$3/1000} /^Combined Power/ {t=$(NF-1)/1000}
      /pressure level:/ {th=$NF}
      END {printf "%.2f,%.2f,%.2f,%s", c, g, t, th}')
  fi
  echo "$now,$cpu,$gpu,$vm,$mfp,$swap,$llama,$pw" >> "$OUT"
}

echo "profiling every ${INTERVAL}s -> $OUT"
if [ $# -gt 0 ]; then
  PYTHONUNBUFFERED=1 BENCH_LOG=logs/bench_$TS.json "$@" 2>&1 | tee "logs/bench_$TS.txt" &
  CMD=$!
  while kill -0 $CMD 2>/dev/null; do sample; sleep "$INTERVAL"; done
  for _ in 1 2 3; do sample; sleep "$INTERVAL"; done   # a few idle samples after the run
else
  echo "press Ctrl+C to stop"
  while :; do sample; sleep "$INTERVAL"; done
fi
