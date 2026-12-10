# Local Qwen4 35B-A3B (llama.cpp)

Qwen4 35B-A3B running locally on an Apple silicon Mac with llama.cpp (tested on an
M5 Pro with 48 GB),
exposed as an OpenAI-compatible API for OpenClaw and other tools. Nothing starts
automatically: start the server when you need it and stop it when you are done.

## Files

| File | What it is |
|---|---|
| `models/` (not in git) | `Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf`, the model (unsloth UD-Q4_K_M, 35.2 GB), and `mmproj-F16.gguf`, the image encoder (0.9 GB). Or set `MODEL_DIR`. |
| `.env.example` | Optional settings; copy to `.env` (not in git) |
| `start.sh` | Starts the server |
| `stop.sh` | Stops the server and frees its memory |
| `test.sh` | Quick check: model list, one chat, one tool call |
| `bench.py` | 10-test capability and speed benchmark, plus a multi-turn agent prompt-cache test |
| `cachetest.sh` | Compares prompt-cache settings with the agent test (restarts the server per setting) |
| `profile.sh` | Records CPU, GPU, memory, swap and power while a command runs |
| `report.py` | Builds an HTML report from a profiled benchmark run |
| `logs/` (not in git) | Benchmark, profile and report output |

## Model files

The GGUF files are too big for git. Download them from unsloth's Qwen4-35B-A3B
GGUF repo on Hugging Face into `models/` here, or keep them anywhere and tell
`start.sh` where they are, once, in `.env`:

```bash
cp .env.example .env
# then edit .env:  MODEL_DIR=/path/to/your/gguf/folder
```

## Start

```bash
cd qwen4-35b-a3b/mac     # from the repo root
./start.sh
```

The server runs in that Terminal window and is ready in about 10 seconds, when it
prints `listening on http://127.0.0.1:8081`. The very first request takes about a
second longer while the weights are pinned to the GPU.

To run it in the background instead, so you can close the window:

```bash
nohup ./start.sh > logs/server.log 2>&1 &
```

Options (environment variables):

| Variable | Default | Example |
|---|---|---|
| `MODEL_DIR` | `models` | folder with the GGUF files |
| `PORT` | `8081` (8080 is often taken, e.g. by Docker) | `PORT=9000 ./start.sh` |
| `CTX` | `32768` | `CTX=65536 ./start.sh` (uses more memory) |
| `MODEL` | the Q4 file in `MODEL_DIR` | path to any other GGUF |
| `MTP` | `1` (on) | `MTP=0 ./start.sh` turns multi-token prediction off |
| `MTP_N` | `2` | tokens drafted per step; 2 was fastest overall |
| `VISION` | `1` (on when the mmproj file exists) | `VISION=0 ./start.sh` skips image support, saves about 1 GB |
| `CKPT_STEP`, `CKPT_N`, `CACHE_RAM` | llama.cpp defaults | prompt-cache experiments only (see below) |

All of these can also go in `.env`; a variable set on the command line wins.
Any extra arguments go straight to llama-server.

## Stop

- Foreground: press `Ctrl+C` in the server window.
- Background, or from anywhere: `./stop.sh`

Stopping releases all of the model's memory (about 23 GB of GPU memory plus a few GB of regular memory) back to macOS
immediately.

Check whether it is running: `pgrep -l llama-server`

## Check it works

```bash
./test.sh
```

Expect a model list, `hello from qwen4`, and a `get_weather` tool call.

## OpenClaw settings

| Setting | Value |
|---|---|
| Provider type | OpenAI-compatible |
| Base URL | `http://localhost:8081/v1` |
| API key | any placeholder, e.g. `sk-local` (no key is checked) |
| Model ID | `qwen4-35b-a3b` |
| Context window | `32768` |
| Max output tokens | `8192` is a sensible cap |

Endpoints the server provides under the base URL:

| Endpoint | Use |
|---|---|
| `POST /v1/chat/completions` | Chat, streaming, tool calls, JSON output (what OpenClaw uses) |
| `GET /v1/models` | Lists `qwen4-35b-a3b` |
| `POST /v1/completions` | Plain text completion |
| `GET /health` | Returns 200 when the model is loaded |

The server only listens on `127.0.0.1`, so it is not reachable from other machines.

## Images (vision)

The model can read images, but its image encoder lives in a separate file,
`mmproj-F16.gguf` (0.9 GB, from the same unsloth repo). `start.sh` loads it
automatically when the file is in `MODEL_DIR`; the server log then shows
`loaded multimodal model, 'mmproj-F16.gguf'`. Without it, chat UIs report that
images need a vision-capable model.

- Built-in web chat: open `http://localhost:8081` and attach an image.
- API: send the image as an `image_url` content part (a `data:image/jpeg;base64,...`
  URL works) in `/v1/chat/completions`, the same way as for OpenAI models.
- `VISION=0 ./start.sh` skips the encoder and saves about 1 GB of memory.

Tested offline: shown a photo of a parrot, it answered "a scarlet macaw". Vision and
MTP load together without errors.

## Speed: multi-token prediction (MTP)

The model file contains a small built-in draft head that guesses the next tokens;
the main model checks them in one pass. `start.sh` turns it on by default
(`--spec-type draft-mtp --spec-draft-n-max 2`). Measured on an M5 Pro (48 GB), 400 tokens,
temperature 0:

| Setting | Code | Prose |
|---|---|---|
| No MTP | 57 t/s | 56 t/s |
| MTP, draft 1 | 74 t/s (89% accepted) | 64 t/s |
| **MTP, draft 2 (default)** | **84 t/s (83% accepted)** | **64 t/s** |
| MTP, draft 3 | 84 t/s | 58 t/s |
| MTP, draft 4 | 84 t/s | 53 t/s |

Code and structured output gain most because they are predictable. Things that
did not help: 8-bit KV cache (no change at short context), 6 vs default threads
(same), larger batch sizes for prompt reading (512, the default, was fastest at
about 1,200 t/s).

## Prompt cache for OpenClaw (faster later turns)

OpenClaw sends its long system prompt and all tool definitions (often 10,000+
tokens) with every request. The server keeps each conversation's processed prompt
and on the next request only processes what is new. This is on by default and
needs no settings.

Measured with `./cachetest.sh` (2026-12-10, 6-turn tool-calling session, ~9k-token
system prompt and 16 tools, MTP and vision on):

| Request | Prompt tokens | Reused from cache | Time to first token |
|---|---|---|---|
| Turn 1 (cold) | 8,952 | 0 | 9.5 s |
| Turns 2-6 | 9,400-11,300 | all but the newly added 20-800 | 0.4-1.0 s (avg 0.5-0.6 s) |
| New session, same system prompt | 8,930 | 8,914 | 0.1 s |

So the long prompt is processed once per server start; after that every turn and
every new OpenClaw session skips it. It made no difference whether the client sends
the previous turn's thinking back. MTP speed was unchanged (78-79 t/s on reasoning
and code, 60 t/s on long prose).

How it works on this model: Qwen4 35B-A3B is a hybrid model. 30 of its 41 layers
keep a running state instead of a per-token cache, so a cached prompt can only be
rewound to a saved checkpoint. llama.cpp places checkpoints at the end of the
system prompt and tools and just before each reply, which covers agent turns.
Settings that did not help, and so are left at llama.cpp's defaults:

- Denser checkpoints (`CKPT_STEP=1024` or `256`): no gain; 256 was slower.
- `--cache-reuse`: shifts cached chunks into place, which recurrent layers cannot do.
- Turning MTP or vision off: no effect on reuse.

`start.sh` still accepts `CKPT_STEP`, `CKPT_N` and `CACHE_RAM` (MiB of RAM for
prompts parked from idle slots, default 8192) for experiments. The cache lives in
memory only and is lost when the server stops.

To measure again (restarts the server for each setting, then stops it; about 20 minutes):

```bash
./cachetest.sh                 # defaults vs denser checkpoints vs MTP off vs vision off
python3 bench.py agent         # just the agent test against a running server
```

## Thinking on or off

Thinking (reasoning before answering) is on by default. It helps with harder
problems but adds tokens and latency. To turn it off for a request, add this to the
request body (OpenClaw: extra body / extra parameters, if it offers that):

```json
"chat_template_kwargs": {"enable_thinking": false}
```

The model's thinking appears in `reasoning_content`, separate from the answer.

## Memory and the GPU limit

The model uses about 23 GB of GPU memory plus about 4 GB of regular memory. On a
48 GB Mac it fits under macOS's default GPU limit, so no change is needed. While it runs, other
apps have less room (free memory dropped to about 17% in testing), so keep heavy
apps light.

If you ever load a bigger model or context and it fails to load or crawls, raise
the GPU limit until the next reboot:

```bash
sudo sysctl iogpu.wired_limit_mb=40960
```

Undo it with `sudo sysctl iogpu.wired_limit_mb=0`. On a 48 GB Mac, do not go above
about 42 GB (leave macOS at least 6 GB).

## Running Ollama at the same time

Ollama uses port 11434, so there is no conflict. With this model loaded, small
models (1B to 4B, 1 to 3 GB) fit; 7B and larger are too tight, so
stop this server first. Setting `OLLAMA_KEEP_ALIVE=1m` makes Ollama release memory
soon after use.

## Benchmark and report

With the server running:

```bash
python3 bench.py                         # all 10 tests
python3 bench.py agent                   # multi-turn agent prompt-cache test
python3 bench.py 3 9                     # only tests 3 and 9
POWER=1 ./profile.sh python3 bench.py    # benchmark + system profile (POWER=1 asks for sudo)
python3 report.py                        # HTML report for the newest profiled run
```

The report is written to `logs/report_<time>.html`. Its memory chart uses this
Mac's total RAM (`MEM_GB=64 python3 report.py` overrides it).

Results from the first run (Q4, M5 Pro 48 GB, 2026-12-09): about 53 tokens/s generation,
about 0.25 s to first token on normal prompts, up to about 1,075 tokens/s prompt
reading, about 24 W while generating, no thermal throttling.

## Recommended sampling

`start.sh` sets Qwen's recommended non-thinking defaults (temperature 0.7, top_p
0.8, top_k 20, presence_penalty 1.5). For thinking-heavy work, Qwen suggests
temperature 1.0, top_p 0.95, top_k 20, presence_penalty 0; a client can override
these per request.

## Updating

```bash
brew upgrade llama.cpp
```

Newer model quants are at https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF.
