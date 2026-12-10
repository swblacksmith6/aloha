# aloha

A LOcal Host Ai repo: scripts for running open-weight models on your own hardware,
each exposed as an OpenAI-compatible API for coding agents and other tools.

| Model | Platform | Folder | Engine |
|---|---|---|---|
| Qwen4 35B-A3B | Apple silicon Mac | [`qwen4-35b-a3b/mac`](qwen4-35b-a3b/mac) | llama.cpp (Homebrew), runs natively |
| Qwen4 35B-A3B | NVIDIA GPU (Linux) | [`qwen4-35b-a3b/nvidia`](qwen4-35b-a3b/nvidia) | llama.cpp CUDA or vLLM, in Docker |

Each folder has its own README with setup, start/stop, a smoke test, a benchmark
(`bench.py`), a system profiler (`profile.sh`) and an HTML report (`report.py`).

## What is not in git

- Model files (`*.gguf`, `models/`): download them as each README describes.
- `logs/` and `report_*.html`: benchmark and profile output from your machine.
- `.env`: local settings and API keys. Copy `.env.example` to `.env` and edit it.
