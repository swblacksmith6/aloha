# Qwen4 35B-A3B on an NVIDIA A100 (Docker), for opencode

This folder runs the same model as the Mac setup in `../mac`, on a Linux machine
with one NVIDIA A100, as a Docker container. The container serves an
OpenAI-compatible API with the same model id (`qwen4-35b-a3b`), so opencode (or
OpenClaw) only needs a new base URL. The scripts mirror the Mac workflow:
start/stop, smoke test, benchmark, system profile and HTML report.

Checked against the docs on 2026-12-10. Image tags and flags for Qwen4 are new and
still moving, so re-check the links at the bottom if a flag is rejected.

## Files

| File | What it is |
|---|---|
| `start.sh` | `./start.sh up` / `down` / `restart` / `status` / `logs` around docker compose |
| `.env.example` | All settings (engine, port, API key, context, MTP, vision). Copy to `.env` (not in git) |
| `docker-compose.yml` | llama.cpp CUDA container (default engine) |
| `docker-compose.vllm.yml` | vLLM container (A100 80 GB only) |
| `test.sh` | Quick check: health, model list, one chat, one tool call |
| `bench.py` | The Mac's 10-test capability and speed benchmark, plus the agent prompt-cache test. Now also reports MTP acceptance and works with vLLM |
| `profile.sh` | Records GPU (utilization, memory, power, temperature, clocks, throttling), CPU and RAM while a command runs, via `nvidia-smi` |
| `report.py` | Builds an HTML report from a profiled benchmark run, with NVIDIA charts |
| `models/` (not in git) | Put the GGUF files here (llama.cpp engine) |
| `logs/` (not in git) | Benchmark, profile and report output |

## Which engine to use

| | llama.cpp (CUDA), default | vLLM |
|---|---|---|
| Fits A100 **40 GB** | Yes (tight, see notes) | No: FP8 weights alone are 39.7 GB |
| Fits A100 **80 GB** | Yes, lots of room | Yes |
| Weights | The same GGUF you already have (UD-Q4_K_M, 35.2 GB) | `Qwen/Qwen4-35B-A3B-FP8` from Hugging Face |
| Behaviour | Identical to the Mac: MTP, vision, tool calls, `--jinja` | Higher throughput, better with several users or parallel agents |
| Officially tested on A100 | llama.cpp CUDA runs on any recent NVIDIA GPU | **No.** vLLM's Qwen4 recipe targets Hopper/Blackwell; A100 needs the changes below |

**Recommendation:** start with **llama.cpp**. It works on both A100 sizes, reuses
the files you have, and behaves exactly like the Mac server you already tested.
Try vLLM only on an 80 GB card, and only if you need more speed or several
concurrent sessions. Switching is one setting: `ENGINE=vllm` in `.env`.

### On an A100 80 GB specifically

| Engine | Verdict for A100 80 GB |
|---|---|
| **llama.cpp** (GGUF) | Best for one user / one opencode session. Unsloth measured **about 216 to 219 tokens/s on an A100** with MTP depth 2 (195 at depth 1), against about 75 on the Mac. Simple, proven, same behaviour as the Mac. |
| **vLLM** (FP8) | Best for several sessions or agents at once: continuous batching gives far more total tokens/s. On A100 the FP8 weights run in 16-bit math (no FP8 hardware), so single-request speed is not expected to beat llama.cpp. No published A100 numbers yet. |
| **SGLang** | Fastest on Hopper/Blackwell, but its Qwen4 recipe lists no Ampere GPU and its FP8 indexer needs SM90+. Not recommended on A100 until that changes. |
| **Unsloth** | Not a separate server engine: it makes the GGUF files used here (and runs llama.cpp under the hood in its own app). |

There are no AWQ/GPTQ 4-bit checkpoints of Qwen4 yet (only for Qwen3.6), and BF16
(72.7 GB on the GPU) leaves almost no room for context on 80 GB, so FP8 is the
vLLM choice. On 80 GB, the higher-quality `UD-Q6_K_XL` (52.2 GB) or `UD-Q8_K_XL`
(62.3 GB) GGUFs also fit with llama.cpp, at some cost in speed (see 6.4).

Why A100 is a special case: the A100 (compute capability 8.0, "Ampere") has no
FP8 or FP4 hardware. vLLM can still load FP8 weights on it (it unpacks them to
16-bit on the fly), but the NVFP4 KV-cache and FP8 indexer flags in vLLM's
official Qwen4 command need Ada/Hopper or newer, so `docker-compose.vllm.yml`
leaves them out.

---

## 1. Prerequisites on the A100 machine

Linux (Ubuntu 22.04/24.04 assumed), a recent NVIDIA driver, Docker, and the NVIDIA
Container Toolkit. `curl` and `python3` for the scripts (both are standard).

### 1.1 Driver

```bash
nvidia-smi
```

It should list the A100 and a "CUDA Version" of 12.8 or higher (driver 570 or
newer). The vLLM image is built on a recent CUDA, so a driver from the 580 series
or newer is the safe choice.

Also check that MIG (GPU partitioning) is off, otherwise the container only sees a
slice of the card:

```bash
nvidia-smi --query-gpu=mig.mode.current --format=csv   # should say Disabled or [N/A]
```

### 1.2 Docker

```bash
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER   # log out and back in afterwards
```

### 1.3 NVIDIA Container Toolkit

This is what lets containers see the GPU.

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Check that a container can see the GPU:

```bash
docker run --rm --gpus all ubuntu nvidia-smi
```

### 1.4 Get this folder onto the A100 machine

Either clone the repo there and link this folder to `~/qwen4`:

```bash
# on the A100 machine
git clone <repo-url> ~/aloha
ln -s ~/aloha/qwen4-35b-a3b/nvidia ~/qwen4
```

or copy just this folder from a checkout on the Mac:

```bash
# on the Mac, from the repo root
scp -r qwen4-35b-a3b/nvidia user@a100-host:~/qwen4
```

Everything below runs on the A100 machine in `~/qwen4`.

```bash
cd ~/qwen4
cp .env.example .env
chmod +x start.sh test.sh profile.sh
```

Edit `.env`: set `API_KEY` to a long random string (`openssl rand -hex 24`; the
containers refuse to start without one), and `CTX=32768` on a
40 GB card.

---

## 2. Get the model

### llama.cpp engine (default)

Copy the files you already have from the Mac (fastest on the same network):

```bash
# on the Mac, from the repo root (or cd to your MODEL_DIR instead)
cd qwen4-35b-a3b/mac/models
scp Qwen4-35B-A3B-UD-Q4_K_M-0000*-of-00002.gguf mmproj-F16.gguf user@a100-host:~/qwen4/models/
```

or download them on the A100 machine:

```bash
pip install -U "huggingface_hub[cli]"
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "*UD-Q4_K_M*" "mmproj-F16.gguf" \
  --local-dir ~/qwen4/models
find ~/qwen4/models -name "*.gguf"
```

Unsloth sometimes puts split files in a sub-folder (for example
`models/UD-Q4_K_M/`). If so, set `MODEL_FILE=UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`
in `.env`. Only the first shard is named; llama.cpp finds the second itself.

### vLLM engine

Nothing to do by hand: the first `./start.sh up` downloads `Qwen/Qwen4-35B-A3B-FP8`
(about 40 GB) into `~/.cache/huggingface`. Set `HF_TOKEN` in `.env` if downloads
are rate-limited. The host also needs about 20 GB of free RAM for vLLM's FP8 setup.

---

## 3. Start and stop

```bash
./start.sh up        # start in the background, waits until /health answers
./start.sh status    # container state and health
./start.sh logs      # follow the log (Ctrl+C stops following, not the server)
./start.sh down      # stop and free all GPU memory
./start.sh restart   # after changing .env
```

`up` prints `ready after Ns: base URL http://localhost:8081/v1` when the model is
loaded. llama.cpp is ready in well under a minute once the files are local. vLLM's
first start downloads the weights and compiles kernels, which can take 10 to 20
minutes; later starts are faster.

Any setting can be overridden for one run without editing `.env`:

```bash
MTP=0 ./start.sh restart           # no speculative decoding
MTP_N=3 ./start.sh restart         # draft 3 tokens per step
VISION=0 CTX=32768 ./start.sh up   # text only, 32k context
ENGINE=vllm ./start.sh up          # use vLLM instead of llama.cpp
```

The container restarts by itself after a reboot (`restart: unless-stopped`).
Run `./start.sh down` to stop it for good; it then stays off until the next `up`.

### Settings (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `ENGINE` | `llamacpp` | or `vllm` |
| `PORT` | `8081` | port on the host |
| `API_KEY` | none, required | key clients must send; use a long random string |
| `GPU` | `0` | which GPU |
| `CTX` | `65536` (llama.cpp), `131072` (vLLM) | context length; use `32768` on 40 GB |
| `MTP` | `1` | speculative decoding with the built-in MTP head; `0` turns it off |
| `MTP_N` | `2` (llama.cpp), `3` (vLLM) | tokens drafted per step |
| `VISION` | `1` | image input; `0` saves about 1 GB |
| `MODELS_DIR`, `MODEL_FILE` | `./models`, the Q4 first shard | llama.cpp only |
| `NP` | `1` | llama.cpp parallel slots (see Speed tuning) |
| `UBATCH` | `512` | llama.cpp prompt batch size (see Speed tuning) |
| `GPU_UTIL`, `MAX_SEQS` | `0.92`, `16` | vLLM only: share of VRAM to use, max concurrent requests |
| `EXTRA_ARGS` | empty | any other server flags |

**A100 40 GB notes (llama.cpp).** Weights (35.2 GB) plus the image encoder (0.9 GB)
plus cache and buffers come to about 38 GB, close to the limit. If the log shows an
out-of-memory error at start, in this order: set `VISION=0`, lower `CTX` to
`16384`, or move a few expert layers to system RAM with
`EXTRA_ARGS=--n-cpu-moe 4` (slower, but keeps everything else on the GPU), or use
the smaller `UD-Q3_K_XL` quant from the same Hugging Face repo.

### 3.1 Running vLLM (A100 80 GB)

vLLM runs from its own compose file, `docker-compose.vllm.yml`, with the same
`start.sh`, `test.sh`, bench and report as llama.cpp. You choose it, and its port,
in `.env`:

```bash
# .env
ENGINE=vllm
PORT=8081          # any free host port; start.sh, test.sh and bench.py all read it
API_KEY=change-me-to-a-long-random-string
CTX=131072         # 128k context
MTP=1              # MTP speculative decoding on
MTP_N=3            # draft tokens per step (vLLM's recipe uses 3)
VISION=1
#GPU_UTIL=0.92     # share of the 80 GB vLLM may use
#MAX_SEQS=16       # max concurrent requests
#HF_TOKEN=hf_...   # if Hugging Face downloads are rate-limited
```

Then the flow is the same as for llama.cpp:

```bash
./start.sh up        # first start downloads ~40 GB and compiles kernels: 10-20 min
./start.sh logs      # optional: watch progress; ready at "Application startup complete"
./test.sh            # health, model list, chat, tool call
./profile.sh python3 bench.py && python3 report.py
./start.sh down      # stop and free the GPU
```

What happens behind `./start.sh up` with `ENGINE=vllm`:

- `docker compose -f docker-compose.vllm.yml up -d` starts the `qwen4-vllm`
  container from `vllm/vllm-openai:qwen4`.
- The container listens on 8000 inside; compose publishes it on the host as
  `PORT` from `.env` (`"${PORT:-8081}:8000"`), so clients always use
  `http://<host>:<PORT>/v1`.
- The model is `Qwen/Qwen4-35B-A3B-FP8`, served under the id `qwen4-35b-a3b`, with
  the `qwen4` tool-call and reasoning parsers, prefix caching, and MTP built from
  `MTP`/`MTP_N` (`--speculative-config {"method":"mtp",...}`).
- Weights are cached in `~/.cache/huggingface` on the host (change with
  `HF_CACHE` in `.env`), so later starts skip the download.
- `start.sh` waits up to 30 minutes for `/health` to answer, and prints the last
  log lines if the container stops.

To change a setting, edit `.env` and run `./start.sh restart`. To try a value once
without editing: `MTP_N=1 ./start.sh restart`. To go back to llama.cpp, run
`./start.sh down` first (so the two never hold the GPU or the port at once), then
set `ENGINE=llamacpp`.

If vLLM fails to start on the A100: turn MTP off first (`MTP=0`), then lower `CTX`
(the log states the largest context that fits), then lower `GPU_UTIL` if another
process uses the GPU. The flags vLLM's official command uses for newer GPUs
(`--kv-cache-dtype nvfp4`, FP8 indexer) are deliberately left out.

---

## 4. Check it works

```bash
./test.sh
```

Expect `HTTP 200`, the model list, `-> OK` after the chat and the tool call, and
`all checks passed`. From another machine:
`BASE=http://a100-host:8081/v1 API_KEY=... ./test.sh`.

GPU use while it runs: `watch -n1 nvidia-smi`.

---

## 5. Benchmark, profile and report

Same workflow as on the Mac:

```bash
python3 bench.py                           # all 10 tests
python3 bench.py agent                     # multi-turn agent prompt-cache test
python3 bench.py 3 9                       # only tests 3 and 9
./profile.sh python3 bench.py              # benchmark + GPU/CPU/RAM profile
python3 report.py                          # HTML report for the newest profiled run
python3 report.py <run> --baseline <older> # adds a before-vs-after section
```

bench.py and test.sh take `PORT` and `API_KEY` from `.env`, whichever engine is
running. The report is written to `logs/report_<time>.html`; copy it to the Mac to open it
(`scp user@a100-host:~/qwen4/logs/report_*.html .`). It shows speed per test, MTP
acceptance, GPU utilization and memory-controller load, power, temperature,
clocks, throttling, VRAM, host RAM and swap. No sudo is needed: `nvidia-smi`
reports power and temperature for any user.

To compare the A100 with the Mac, the bench numbers are directly comparable
(same tests, same prompts). Pass a Mac run as `--baseline` only after copying its
`logs/bench_<run>.json` into this folder's `logs/`.

---

## 6. Speed tuning on NVIDIA

Decode speed (tokens/s while writing) is limited by memory bandwidth: every token
reads the active weights from VRAM. The A100 has about 1.6 TB/s (40 GB) or
2.0 TB/s (80 GB), far more than any Mac, and much more compute too, so the
trade-offs differ from the Mac. Measure every change with
`./profile.sh python3 bench.py` and compare with `--baseline`.

### 6.1 Multi-token prediction (biggest single win)

The model ships with an MTP draft head: it guesses the next few tokens and the main
model checks them in one pass. It is on by default in both engines.

- **Draft length.** On the Mac, 2 was best because extra drafts cost compute. The
  A100 has spare compute, so 3 may now win for code and tool calls. Sweep it:

  ```bash
  for n in 0 1 2 3 4; do
    if [ $n = 0 ]; then MTP=0 ./start.sh restart; else MTP_N=$n ./start.sh restart; fi
    ./profile.sh python3 bench.py
  done
  python3 report.py                          # newest; use --baseline <run> to compare two
  ```

  Keep the value with the best average and the best code/tool-call tests.
- **Read the acceptance rate.** bench.py prints `MTP draft acceptance` (llama.cpp)
  and the report shows it. Above about 70%, try one more draft token; well below
  50%, one fewer. For vLLM, look at the counters:
  `curl -s -H "Authorization: Bearer $API_KEY" localhost:8081/metrics | grep spec_decode`.
- **With many concurrent requests** (vLLM, several agents), speculation helps less
  because the GPU is already busy. Drop to `MTP_N=1` or `MTP=0` if total
  throughput falls under load.

### 6.2 Prompt reading (time to first token)

Agent tools send 10k+ token prompts, so prompt speed matters as much as decode.

- **llama.cpp batch size.** The CUDA backend often reads prompts faster with a
  larger physical batch. Try `UBATCH=1024` and `UBATCH=2048` (with the default
  `-b 2048`) and watch "Peak prompt speed" in the report.
- **Prompt cache.** Kept from the Mac: checkpoints every 1,024 tokens so later agent
  turns only process what is new. On 80 GB, raise `CACHE_RAM` (host RAM for parked
  prompts) if several conversations alternate. vLLM does this with
  `--enable-prefix-caching`, already on.
- **vLLM chunked prefill.** `EXTRA_ARGS=--max-num-batched-tokens 16384` lets vLLM
  read long prompts in bigger chunks; higher values raise prompt speed at some cost
  to other requests' latency.

### 6.3 Several sessions at once

- **llama.cpp:** `NP=2` (or more) gives parallel slots with continuous batching.
  Each request gets a share of `CTX`, so raise `CTX` with it (for example `NP=2
  CTX=131072` gives about 64k per slot on 80 GB; the log line `n_ctx_slot` shows
  the real value). Total tokens/s rises; each single request gets a bit slower.
- **vLLM** is built for this: `MAX_SEQS` caps concurrent requests, and
  `GPU_UTIL=0.95` gives more room for cache. For one user and one agent,
  llama.cpp with MTP is usually just as fast.

### 6.4 Memory and context

- **Hybrid model, small cache.** Only 11 of 41 layers keep a per-token KV cache, so
  long context is cheap. On 80 GB with llama.cpp, `CTX=131072` or more fits easily.
- **8-bit KV cache** (`EXTRA_ARGS=-ctk q8_0 -ctv q8_0` for llama.cpp) halves cache
  memory. Useful on 40 GB for longer context; it did not change speed on the Mac.
  For vLLM, `EXTRA_ARGS=--kv-cache-dtype fp8` may work on A100; remove it if the
  server refuses to start.
- **Higher-quality quant on 80 GB.** With room to spare, a bigger unsloth GGUF
  (Q6 or Q8 class, check sizes on Hugging Face) gives answers closer to the full
  model: `UD-Q6_K_XL` (52.2 GB) or `UD-Q8_K_XL` (62.3 GB) from the same repo, set
  via `MODEL_FILE`. Decode gets somewhat slower because more bytes are read per
  token; measure it with the bench.

### 6.5 GPU settings on the host (need sudo)

```bash
sudo nvidia-smi -pm 1                       # persistence mode: driver stays loaded, faster starts
nvidia-smi -q -d POWER | grep -i limit      # current and max power limit
sudo nvidia-smi -pl <max>                   # raise to the card's max (400 W SXM, 250-300 W PCIe)
nvidia-smi -q -d PERFORMANCE                # shows any active throttle reason
```

If the report says the GPU throttled (power cap or thermal), raise the power limit
or improve cooling; on a cloud VM, these are usually fixed by the provider.
`sudo nvidia-smi -lgc 1410` locks the A100 at its top clock for steadier numbers
between runs; `sudo nvidia-smi -rgc` undoes it.

### 6.6 Things that make it slower

- `--n-cpu-moe` / `-ngl` below 99: anything on the CPU costs a lot. Use only to fit
  40 GB.
- vLLM `--enforce-eager`: disables CUDA graphs; much slower decode.
- Thinking on for simple tasks: the fastest token is one never generated. Send
  `"chat_template_kwargs": {"enable_thinking": false}` (or
  `"reasoning_effort": "low"`) for routine edits.

---

## 7. Reaching the server from your laptop

The container listens on port 8081 of the A100 machine. Two ways to use it from
the Mac:

- **SSH tunnel (simplest and private).** On the Mac:

  ```bash
  ssh -N -L 8082:localhost:8081 user@a100-host
  ```

  Then the server is at `http://localhost:8082/v1` on the Mac. Port 8082 avoids a
  clash with the local Mac server on 8081.

- **Direct over the network.** Use `http://a100-host:8081/v1`, keep the API key
  set, and open the port only to your own network (for example
  `sudo ufw allow from 192.168.1.0/24 to any port 8081`). Do not expose it to the
  internet without a reverse proxy and TLS.

---

## 8. opencode configuration

Put this in `~/.config/opencode/opencode.json` (all projects) or in
`opencode.json` at the root of one project. Change `baseURL` to match section 7.

### opencode v2 (current docs)

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "a100": {
      "name": "Qwen4 on A100",
      "package": "@opencode/ai/providers/openai-compatible",
      "env": ["QWEN4_A100_API_KEY"],
      "settings": {
        "baseURL": "http://localhost:8082/v1"
      },
      "models": {
        "qwen4-35b-a3b": {
          "name": "Qwen4 35B-A3B (A100)",
          "limit": { "context": 65536, "output": 8192 }
        }
      }
    }
  }
}
```

Then, in the shell you start opencode from:

```bash
export QWEN4_A100_API_KEY='<API_KEY from .env on the server>'
opencode
```

With vLLM, opencode v2 also has a built-in `vllm` provider:
`"vllm": { "settings": { "baseURL": "http://localhost:8082/v1" } }`.

### opencode v1 (older installs)

If `opencode --version` shows 1.x, the keys are named differently:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "a100": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Qwen4 on A100",
      "options": {
        "baseURL": "http://localhost:8082/v1",
        "apiKey": "{env:QWEN4_A100_API_KEY}"
      },
      "models": {
        "qwen4-35b-a3b": {
          "name": "Qwen4 35B-A3B (A100)",
          "limit": { "context": 65536, "output": 8192 }
        }
      }
    }
  }
}
```

In opencode, pick the model with `/models` and choose "Qwen4 35B-A3B (A100)".
Set `limit.context` to the server's `CTX` (divided by `NP` if you use parallel
slots); opencode uses it to decide when to compact the conversation.

---

## 9. Quick reference

| Task | Command (on the A100 machine, in `~/qwen4`) |
|---|---|
| Start / stop | `./start.sh up` / `./start.sh down` |
| Status / log | `./start.sh status` / `./start.sh logs` |
| Smoke test | `./test.sh` |
| Benchmark + report | `./profile.sh python3 bench.py && python3 report.py` |
| Update image | `docker compose pull` (or `-f docker-compose.vllm.yml pull`), then `./start.sh restart` |
| GPU use | `nvidia-smi` |

| Client setting | Value |
|---|---|
| Base URL | `http://localhost:8082/v1` (SSH tunnel) or `http://a100-host:8081/v1` |
| API key | `API_KEY` from `.env` |
| Model id | `qwen4-35b-a3b` |
| Context | 32k (40 GB), 64k (80 GB, llama.cpp default), 128k (80 GB, vLLM default) |

If llama.cpp exits with "unknown argument: --spec-type", the image is older than
your Mac build: run `docker compose pull`, or set `MTP=0`.

## Sources

- vLLM Qwen4 35B-A3B recipe: https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B
- vLLM day-0 blog post (image `vllm/vllm-openai:qwen4`, flags): https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b
- llama.cpp Docker images (`ghcr.io/ggml-org/llama.cpp:server-cuda`): https://github.com/ggml-org/llama.cpp/blob/master/docs/docker.md
- NVIDIA Container Toolkit: https://github.com/NVIDIA/nvidia-container-toolkit
- opencode providers (v2): https://opencode.ai/docs/providers
- opencode providers (v1): https://opencode.ai/v1/docs/providers/
- Unsloth GGUF quants: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
- Unsloth Qwen4 guide (quant sizes, A100 speed with MTP): https://unsloth.ai/docs/models/qwen4
- SGLang Qwen4 cookbook (supported GPUs, SM90+ indexer): https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen4-35B-A3B
