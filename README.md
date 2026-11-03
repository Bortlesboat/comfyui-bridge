# comfyui-bridge

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

A FastAPI bridge server + [OpenClaw](https://openclaw.ai) skill that connects your self-hosted [ComfyUI](https://github.com/comfyanonymous/ComfyUI) instance to any chat channel. Generate images, faceswap, animate expressions, transfer styles, and edit photos — all from a chat message, on your own hardware.

```
Chat message → OpenClaw bot → Bridge server → ComfyUI → image delivered back to chat
```

No cloud image APIs. Runs entirely on your own GPU, models and data.

Responsible use: only process images of people who have consented.

---

## Architecture

```
OpenClaw bot (any machine on LAN)
       │
       │  HTTP POST  (comfyui_generate.py)
       ▼
Bridge server  (port 8100, same machine as ComfyUI)
       │
       │  ComfyUI API  (port 8000)
       ▼
ComfyUI Desktop / Server
       │
       ▼
Generated image → downloaded → delivered to chat
```

The **bridge server** (`server/bridge_server.py`) is a FastAPI app that:
- Accepts multipart requests from the skill script
- Builds ComfyUI workflow JSON, submits to ComfyUI API, polls for completion
- Downloads the result image, optionally posts to a Discord webhook for review
- Exposes a `/download/{prompt_id}` endpoint for direct LAN retrieval

The **skill** (`skill/`) is an [OpenClaw](https://openclaw.ai) skill with a `comfyui_generate.py` client script. It handles all 8 generation modes, queues requests offline when the bridge is unreachable, and includes built-in quality gates for faceswap outputs.

---

## Prerequisites

### ComfyUI machine (where the bridge runs)
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) installed and running (port 8000)
- Python 3.10+
- The custom nodes listed below

### OpenClaw machine (where the bot runs)
- [OpenClaw](https://openclaw.ai) installed
- [`uv`](https://github.com/astral-sh/uv) (`brew install uv` on macOS)
- Both machines reachable over LAN (or same machine)

### Required ComfyUI custom nodes

Install via [ComfyUI Manager](https://github.com/ltdrdata/ComfyUI-Manager):

| Node | Required for |
|---|---|
| [ReActor](https://github.com/Gourieff/comfyui-reactor-node) | Faceswap modes |
| [ComfyUI-LivePortrait](https://github.com/kijai/ComfyUI-LivePortrait) | Expression animation |
| [ComfyUI_IPAdapter_plus](https://github.com/cubiq/ComfyUI_IPAdapter_plus) | Style transfer / restyle |
| [WAS Node Suite](https://github.com/WASasquatch/was-node-suite-comfyui) | General utilities |
| [rgthree-comfy](https://github.com/rgthree/rgthree-comfy) | Workflow utilities |
| [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) | FLUX GGUF models (optional) |

### Recommended models

| Model | Use case | Download |
|---|---|---|
| Juggernaut XL Ragnarok | Architecture, objects, general scenes | [CivitAI](https://civitai.com/models/133005) |
| RealVisXL V5.0 Lightning | People, portraits (fast, ~5s) | [CivitAI](https://civitai.com/models/139562) |
| FLUX.1 Dev Q5 GGUF | Maximum photorealism (slow, VRAM-heavy) | [HuggingFace](https://huggingface.co/city96/FLUX.1-dev-gguf) |
| 4x-UltraSharp | Upscaling (enhanced mode) | [CivitAI](https://civitai.com/models/116225) |
| IP-Adapter Plus XL | Style transfer | [HuggingFace](https://huggingface.co/h94/IP-Adapter) |

---

## Setup

### 1. Clone and configure the bridge server

```bash
git clone https://github.com/Bortlesboat/comfyui-bridge
cd comfyui-bridge/server

# Copy and edit the environment file
cp .env.example .env
# Edit .env: set COMFYUI_URL, BRIDGE_PORT, and optionally DISCORD_WEBHOOK_URL
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Start the bridge

```bash
python bridge_server.py
# Bridge listening on http://0.0.0.0:8100
```

To run as a background service, use a systemd unit (Linux) or a startup script (Windows).

### 4. Install the OpenClaw skill

Copy the `skill/` directory into your OpenClaw skills folder:

```bash
cp -r skill/ ~/.openclaw/skills/comfyui-bridge/
```

Set the bridge URL in your OpenClaw machine's environment:

```bash
export COMFYUI_BRIDGE_URL=http://YOUR_BRIDGE_IP:8100
```

Or add it to your LaunchAgent / systemd environment block.

### 5. Verify

```bash
curl http://YOUR_BRIDGE_IP:8100/health
# {"status": "ok", "comfyui": "reachable"}
```

---

## Configuration

All configuration is via environment variables. See `.env.example` for the full list.

| Variable | Default | Description |
|---|---|---|
| `COMFYUI_URL` | `http://127.0.0.1:8000` | ComfyUI API URL |
| `BRIDGE_PORT` | `8100` | Port the bridge listens on |
| `DISCORD_WEBHOOK_URL` | *(empty)* | Optional — post generated images to a Discord channel for review |
| `COMFYUI_BRIDGE_URL` | `http://localhost:8100` | Set on the OpenClaw machine to point at the bridge |

---

## Generation modes

| Mode | Flag | Description |
|---|---|---|
| Text to image | `--prompt` | Generate from a text description |
| Image to image | `-i` + `--prompt` + `--strength` | Edit an existing image with a prompt |
| Faceswap pipeline | `--faceswap-pipeline` | Swap a face + cleanup pass (best quality, ~30s) |
| Basic faceswap | `--faceswap` | Swap a face, no cleanup |
| Targeted faceswap | `--targeted-faceswap` | Swap a specific face in a group photo |
| LivePortrait | `--liveportrait` + `--expression-preset` | Animate expressions on a portrait |
| Style transfer | `--style-transfer` + `--style-ref` | Generate new image in a reference style |
| Restyle | `--restyle` + `--style-ref` + `-i` | Apply a style to an existing photo |
| Enhanced | `--enhanced` | Add FaceDetailer + 4x upscale to any mode |

See `skill/SKILL.md` for full flag reference and routing guide.

---

## Quality gates (faceswap)

Two automatic checks run on every faceswap output before delivery:

**1. Size gate** — ReActor silently outputs a ~2KB blank image when it can't detect a face. Any output under 10KB auto-retries once. If still blank, the script exits with `FACESWAP_BLANK:` and nothing is delivered.

**2. Vision QA** — If [Ollama](https://ollama.ai) is running locally with `gemma3:12b`, the output is checked with a vision prompt before delivery. PASS → deliver. FAIL → rename `_qa_flagged`, still deliver (fail-open), log the warning. Adds ~10-20s. Skipped gracefully if Ollama is unavailable.

---

## Offline queue

When the bridge is unreachable (bridge machine is off, etc.), `comfyui_generate.py` automatically queues requests to `~/.openclaw/faceswap-queue/`. The companion daemon `queue_processor.py` polls every 5 minutes and delivers when the bridge comes back.

Run the daemon:

```bash
python skill/scripts/queue_processor.py --daemon
```

Or install as a LaunchAgent (macOS) — see `docs/` for a plist template.

---

## API reference

The bridge exposes these endpoints:

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Health check — returns `{"status": "ok", "comfyui": "reachable"}` |
| GET | `/capabilities` | Supported modes and models |
| GET | `/diagnostics` | Queue depth, active jobs, model status |
| POST | `/generate` | txt2img |
| POST | `/img2img` | Image-to-image |
| POST | `/faceswap` | Basic faceswap |
| POST | `/faceswap/targeted` | Targeted faceswap |
| POST | `/faceswap/pipeline` | Faceswap + cleanup pipeline |
| POST | `/liveportrait` | Expression animation |
| POST | `/style-transfer` | Style transfer |
| POST | `/restyle` | Restyle |
| GET | `/download/{prompt_id}` | Download completed result by prompt ID |
| GET | `/experiments` | Experiment log (SQLite-backed) |

---

## Workflow files

See `docs/WORKFLOWS.md` for documentation on all 12 ComfyUI workflow JSON files and what models/nodes each requires.

---

## Limitations

- Tested on macOS (Mac Mini + Windows desktop with RTX 3060). Linux should work but hasn't been tested end-to-end.
- The queue daemon's auto-delivery uses `imsg` (macOS iMessage CLI). Adapt `send_imessage()` in `queue_processor.py` for other channels.
- HEIC inputs are auto-converted via `sips` (macOS only). On Linux, install `imagemagick` and swap the conversion call.

---

## Contributing

Pull requests welcome. Please open an issue first to discuss major changes.

1. Fork the repo
2. Create your feature branch
3. Describe in the PR how you tested it (ComfyUI version, GPU, which mode)
4. Submit a PR

---

## Related Projects

- [bitcoin-mcp](https://github.com/Bortlesboat/bitcoin-mcp) — Bitcoin MCP server for AI agents
- [Satoshi API](https://github.com/Bortlesboat/bitcoin-api) — Bitcoin fee intelligence API

## License

MIT — see `LICENSE`.
