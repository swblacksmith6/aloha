#!/bin/bash
# System profiler for LLM runs on a Linux host with an NVIDIA GPU. Writes one CSV row per interval.
#
#   ./profile.sh                          sample until Ctrl+C
#   ./profile.sh python3 bench.py         sample while the command runs, then stop
#   INTERVAL=0.5 ./profile.sh ...         sample every 0.5 s (default 1)
#   GPU=1 ./profile.sh ...                which GPU to watch (default 0)
#
# Output in logs/: profile_<time>.csv, plus bench_<time>.json and bench_<time>.txt
# when bench.py is the command. Then: python3 report.py
# Columns:
#   epoch, cpu_user/sys/idle (%), gpu_util (%), gpu_mem_util (% memory-controller busy),
#   gpu_mem_gb, gpu_mem_total_gb, gpu_power_w, gpu_temp_c, sm_clock_mhz, mem_clock_mhz,
#   throttle (nvidia-smi clock-event reason bitmask), mem_used_gb, mem_total_gb (host RAM),
#   swap_used_mb, llama_cpu (% of one core), llama_rss_gb (server process), gpu_name
set -u
cd "$(dirname "$0")"
command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: run this on the GPU host"; exit 1; }
INTERVAL=${INTERVAL:-1}
GPU=${GPU:-0}
TS=$(date +%Y%m%d-%H%M%S)
mkdir -p logs
OUT=logs/profile_$TS.csv

# Newer drivers call the throttle field clocks_event_reasons; older ones clocks_throttle_reasons.
THR=clocks_event_reasons.active
nvidia-smi -i "$GPU" --query-gpu=$THR --format=csv,noheader >/dev/null 2>&1 || THR=clocks_throttle_reasons.active
Q="utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu,clocks.sm,clocks.mem,$THR"
GPU_NAME=$(nvidia-smi -i "$GPU" --query-gpu=name --format=csv,noheader | head -1 | tr -d ',')

cleanup() {
  trap - EXIT INT TERM
  { pkill -P $$; wait; } 2>/dev/null
  echo
  echo "profile log: $OUT ($(($(wc -l < "$OUT") - 1)) samples)"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

echo "epoch,cpu_user,cpu_sys,cpu_idle,gpu_util,gpu_mem_util,gpu_mem_gb,gpu_mem_total_gb,gpu_power_w,gpu_temp_c,sm_clock_mhz,mem_clock_mhz,throttle,mem_used_gb,mem_total_gb,swap_used_mb,llama_cpu,llama_rss_gb,gpu_name" > "$OUT"

# CPU % from /proc/stat deltas between samples.
read -r _ PU PN PS PI PW PQ PSQ PST _ < /proc/stat
sample() {
  local now cpu gpu mem proc u n s i w q sq st tot
  now=$(date +%s.%N | cut -c1-14)
  read -r _ u n s i w q sq st _ < /proc/stat
  tot=$(( (u-PU)+(n-PN)+(s-PS)+(i-PI)+(w-PW)+(q-PQ)+(sq-PSQ)+(st-PST) ))
  if [ "$tot" -gt 0 ]; then
    cpu=$(awk -v a=$(( (u-PU)+(n-PN) )) -v b=$(( (s-PS)+(q-PQ)+(sq-PSQ) )) -v c=$(( (i-PI)+(w-PW) )) -v t=$tot \
      'BEGIN{printf "%.1f,%.1f,%.1f", 100*a/t, 100*b/t, 100*c/t}')
  else cpu=",,"; fi
  PU=$u PN=$n PS=$s PI=$i PW=$w PQ=$q PSQ=$sq PST=$st
  gpu=$(nvidia-smi -i "$GPU" --query-gpu=$Q --format=csv,noheader,nounits 2>/dev/null | head -1 | awk -F', *' '
    function v(x){ return (x ~ /^[0-9.]+$/) ? x : "" }
    {printf "%s,%s,%.2f,%.2f,%s,%s,%s,%s,%s", v($1), v($2), $3/1024, $4/1024, v($5), v($6), v($7), v($8), $9}')
  [ -z "$gpu" ] && gpu=",,,,,,,,"
  mem=$(awk '/^MemTotal:/{t=$2} /^MemAvailable:/{a=$2} /^SwapTotal:/{st=$2} /^SwapFree:/{sf=$2}
    END{printf "%.2f,%.2f,%.0f", (t-a)/1048576, t/1048576, (st-sf)/1024}' /proc/meminfo)
  # The server runs in a container but its processes are visible on the host.
  proc=$(ps -A -o %cpu=,rss=,args= | awk '/llama-server|vllm|VLLM/ && !/awk/ {c+=$1; r+=$2} END {printf "%.1f,%.2f", c, r/1048576}')
  echo "$now,$cpu,$gpu,$mem,$proc,$GPU_NAME" >> "$OUT"
}

echo "profiling $GPU_NAME (GPU $GPU) every ${INTERVAL}s -> $OUT"
if [ $# -gt 0 ]; then
  PYTHONUNBUFFERED=1 BENCH_LOG=logs/bench_$TS.json "$@" 2>&1 | tee "logs/bench_$TS.txt" &
  CMD=$!
  while kill -0 $CMD 2>/dev/null; do sample; sleep "$INTERVAL"; done
  for _ in 1 2 3; do sample; sleep "$INTERVAL"; done   # a few idle samples after the run
else
  echo "press Ctrl+C to stop"
  while :; do sample; sleep "$INTERVAL"; done
fi
