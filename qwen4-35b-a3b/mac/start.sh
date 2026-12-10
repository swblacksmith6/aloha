#!/bin/bash
# Start llama-server for Qwen4 35B-A3B (unsloth UD-Q4_K_M or UD-Q3_K_XL GGUF).
# OpenAI-compatible API at http://localhost:8081/v1, model id "qwen4-35b-a3b".
# Port 8081 by default (8080 is often taken, e.g. by Docker); override with PORT=xxxx ./start.sh
cd "$(dirname "$0")"
# Optional settings from .env next to this script (copy .env.example). Inline variables win.
if [ -f .env ]; then
  while IFS='=' read -r k v; do
    [[ $k =~ ^[A-Z_][A-Z0-9_]*$ ]] || continue
    v=${v%%#*}; v=${v%"${v##*[![:space:]]}"}
    [ -z "${!k+x}" ] && export "$k=$v"
  done < .env
fi
# Model files are not in git. MODEL_DIR points at the folder that holds them
# (default: models/ next to this script).
MODEL_DIR=${MODEL_DIR:-models}
MODEL_DIR=${MODEL_DIR/#\~/$HOME}
# Prefer the Q4 quant when its files are present, else fall back to Q3.
Q4=$MODEL_DIR/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
Q3=$MODEL_DIR/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
if [ -z "$MODEL" ]; then
  if [ -f "$Q4" ] && [ -f "${Q4/00001-of/00002-of}" ]; then MODEL=$Q4; else MODEL=$Q3; fi
fi
[ -f "$MODEL" ] || { echo "no Qwen4 GGUF found in $MODEL_DIR: set MODEL_DIR (e.g. in .env) or MODEL, see README"; exit 1; }
# Multi-token prediction (MTP) speculative decoding using the draft head built into
# the GGUF. Measured on an M5 Pro: about +47% on code, +13% on prose. MTP=0 turns it off.
SPEC=()
if [ "${MTP:-1}" != 0 ]; then
  SPEC=(--spec-type draft-mtp --spec-draft-n-max "${MTP_N:-2}")
fi
# Prompt cache reuse across turns is on by default (cache_prompt) and needs no flags.
# Qwen4 35B-A3B is a hybrid model (30 recurrent + 11 attention layers), so llama.cpp
# rewinds a cached prompt only to context checkpoints; it places one at the end of the
# system prompt + tools and one just before each reply, which is what agent turns need.
# Measured (cachetest.sh, 2026-12-10): a 9k-token agent prompt takes ~9.5 s cold and
# 0.4-1.0 s on later turns; a new session reuses the whole system prompt + tools.
# Denser checkpoints gave no gain (256 tokens was slower). --cache-reuse (KV shifting)
# does not apply to recurrent layers. Optional overrides, normally unset:
#   CKPT_STEP (--checkpoint-min-step, default 8192)  CKPT_N (--ctx-checkpoints, 32)
#   CACHE_RAM (--cache-ram MiB for prompts parked from idle slots, 8192)
CACHE=()
[ -n "$CKPT_STEP" ] && CACHE+=(--checkpoint-min-step "$CKPT_STEP")
[ -n "$CKPT_N" ] && CACHE+=(--ctx-checkpoints "$CKPT_N")
[ -n "$CACHE_RAM" ] && CACHE+=(--cache-ram "$CACHE_RAM")
# Vision: the image encoder lives in a separate mmproj file (unsloth mmproj-F16.gguf,
# about 0.9 GB). Used automatically when present; VISION=0 skips it to save memory.
VIS=()
MMPROJ=${MMPROJ:-$MODEL_DIR/mmproj-F16.gguf}
if [ "${VISION:-1}" != 0 ] && [ -f "$MMPROJ" ]; then
  VIS=(--mmproj "$MMPROJ")
fi
exec llama-server \
  -m "$MODEL" \
  "${VIS[@]}" \
  --alias qwen4-35b-a3b \
  -c "${CTX:-32768}" -ngl 99 --jinja -fa on \
  "${SPEC[@]}" \
  "${CACHE[@]}" \
  --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0 --presence-penalty 1.5 \
  --host 127.0.0.1 --port "${PORT:-8081}" "$@"
