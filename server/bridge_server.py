"""
ComfyUI Bridge Server — FastAPI service that accepts image generation requests,
queues them to ComfyUI API, and posts results to a Discord webhook.

Designed to run on the same machine as ComfyUI and be called from
an OpenClaw bot over LAN.
"""
import asyncio
import io
import json
import logging
import os
import random
import sqlite3
import time
import uuid
from pathlib import Path

# Load .env file if present (no external dependency needed)
_env_file = Path(__file__).parent / ".env"
if _env_file.exists():
    for line in _env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

# ── Config ────────────────────────────────────────────────────────
COMFYUI_URL = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8000")
DISCORD_WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "")
WORKFLOWS_DIR = Path(__file__).parent / "workflows"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("bridge")

# ── Experiment Tracking DB ────────────────────────────────────
EXPERIMENTS_DB = Path(__file__).parent / "experiments.db"


def _init_experiments_db():
    """Create the experiments table if it doesn't exist."""
    conn = sqlite3.connect(str(EXPERIMENTS_DB))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS generations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prompt_id TEXT UNIQUE NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            mode TEXT NOT NULL,
            model TEXT,
            prompt TEXT,
            seed INTEGER,
            aspect_ratio TEXT,
            enhanced INTEGER DEFAULT 0,
            -- Mode-specific params (JSON blob for flexibility)
            params TEXT DEFAULT '{}',
            -- Results
            generation_time_s REAL,
            output_filename TEXT,
            output_size_bytes INTEGER,
            output_width INTEGER,
            output_height INTEGER,
            -- Manual rating (1-5, NULL = unrated)
            rating INTEGER,
            rating_notes TEXT,
            -- Status
            status TEXT DEFAULT 'completed',
            error_detail TEXT
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_gen_mode ON generations(mode)
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_gen_model ON generations(model)
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_gen_rating ON generations(rating)
    """)
    conn.commit()
    conn.close()
    log.info(f"Experiments DB ready: {EXPERIMENTS_DB}")


def log_generation(prompt_id: str, mode: str, model: str | None, prompt: str | None,
                   seed: int | None, aspect_ratio: str | None, enhanced: bool,
                   params: dict, generation_time_s: float, output_filename: str,
                   output_size_bytes: int, output_width: int | None = None,
                   output_height: int | None = None, status: str = "completed",
                   error_detail: str | None = None):
    """Log a generation to the experiments DB."""
    try:
        conn = sqlite3.connect(str(EXPERIMENTS_DB))
        conn.execute("""
            INSERT OR REPLACE INTO generations
            (prompt_id, mode, model, prompt, seed, aspect_ratio, enhanced,
             params, generation_time_s, output_filename, output_size_bytes,
             output_width, output_height, status, error_detail)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (prompt_id, mode, model, prompt, seed, aspect_ratio, int(enhanced),
              json.dumps(params), generation_time_s, output_filename, output_size_bytes,
              output_width, output_height, status, error_detail))
        conn.commit()
        conn.close()
    except Exception as e:
        log.warning(f"Failed to log generation: {e}")


_init_experiments_db()


# ── Required Node Checks ─────────────────────────────────────
REQUIRED_NODES = {
    "core": [
        "KSampler", "CheckpointLoaderSimple", "CLIPTextEncode",
        "VAEDecode", "EmptyLatentImage", "SaveImage",
    ],
    "faceswap": [
        "ReActorFaceSwap",
        "ReActorFaceBoost",
    ],
    "flux": [
        "UnetLoaderGGUF",
    ],
    "ipadapter": [
        "IPAdapterModelLoader",
        "IPAdapterAdvanced",
        "CLIPVisionLoader",
    ],
    "liveportrait": [
        "ExpressionEditor",
    ],
    "enhanced": [
        "FaceDetailer",
        "UltralyticsDetectorProvider",
        "SAMLoader",
        "ImageUpscaleWithModel",
        "UpscaleModelLoader",
        "ImageScaleBy",
    ],
}

_node_status: dict = {}  # populated by check_node_availability()

# Only one generation at a time — ComfyUI queues internally but we want clear 429s
generation_lock = asyncio.Semaphore(1)


async def check_node_availability():
    """Query ComfyUI /object_info and check which required nodes exist."""
    global _node_status
    try:
        r = httpx.get(f"{COMFYUI_URL}/object_info", timeout=15)
        r.raise_for_status()
        available_nodes = set(r.json().keys())
    except Exception as e:
        log.warning(f"Could not fetch /object_info: {e}")
        _node_status = {"error": str(e)}
        return

    _node_status = {}
    for capability, node_list in REQUIRED_NODES.items():
        missing = [n for n in node_list if n not in available_nodes]
        _node_status[capability] = {
            "available": len(missing) == 0,
            "required": node_list,
            "missing": missing,
        }
        if missing:
            log.warning(f"MISSING nodes for '{capability}': {missing}")
        else:
            log.info(f"Capability '{capability}': all {len(node_list)} nodes OK")


# ── Model Profiles ────────────────────────────────────────────────
SDXL_ASPECTS = {
    "4:5":  (832, 1216),
    "9:16": (768, 1344),
    "1:1":  (1024, 1024),
    "16:9": (1344, 768),
    "5:4":  (1216, 832),
}

MODELS = {
    "juggernaut": {
        "name": "Juggernaut XL Ragnarok",
        "workflow_file": "juggernaut_txt2img.json",
        "type": "checkpoint",
        "best_for": "architecture, luxury, wealth scenes, textures, vehicles",
        "prompt_suffix": ", photograph, 35mm film, natural colors, shot on Canon EOS R5, cinematic depth of field, editorial quality",
        "negative": "(worst quality, low quality, illustration, 3d, 2d, painting, cartoons, sketch), text, watermark, logo, blurry, deformed, oversaturated, neon colors, cgi, 3d render",
        "aspects": SDXL_ASPECTS,
        "default_aspect": "1:1",
        "timeout": 300,
    },
    "flux": {
        "name": "FLUX.1 Dev Q5 GGUF",
        "workflow_file": "flux_txt2img.json",
        "type": "flux_gguf",
        "best_for": "maximum photorealism, hero images, textures",
        "prompt_suffix": "",
        "negative": None,
        "aspects": {
            "4:5":  (768, 1024),
            "9:16": (576, 1024),
            "1:1":  (1024, 1024),
            "16:9": (1024, 576),
            "5:4":  (1024, 768),
        },
        "default_aspect": "1:1",
        "timeout": 600,
    },
    "realvis": {
        "name": "RealVisXL V5.0 Lightning",
        "workflow_file": "realvis_lightning.json",
        "type": "checkpoint",
        "best_for": "people, portraits, lifestyle, fast iteration",
        "prompt_suffix": ", photograph, natural lighting, shallow depth of field, editorial portrait",
        "negative": "(worst quality, low quality, illustration, 3d, 2d, painting, cartoons, sketch), text, watermark, logo, blurry, deformed, open mouth",
        "aspects": SDXL_ASPECTS,
        "default_aspect": "1:1",
        "timeout": 120,
    },
}

DEFAULT_MODEL = "juggernaut"


# ── Request Schema ────────────────────────────────────────────────
class GenerateRequest(BaseModel):
    prompt: str = Field(..., description="Image generation prompt")
    model: str = Field(DEFAULT_MODEL, description="Model key: juggernaut, flux, realvis")
    aspect_ratio: str = Field("1:1", description="Aspect ratio: 1:1, 4:5, 9:16, 16:9, 5:4")
    seed: int = Field(-1, description="Seed (-1 for random)")
    enhance: bool = Field(True, description="Add photorealism keywords to prompt")
    enhanced: bool = Field(False, description="Use enhanced workflow (FaceDetailer + 4x-UltraSharp upscale)")


# ── ComfyUI Logic (from AestheticVault generate_images.py) ────────

def load_workflow_template(model_key: str) -> dict:
    """Load the API workflow JSON template for a model."""
    profile = MODELS[model_key]
    wf_path = WORKFLOWS_DIR / profile["workflow_file"]
    with open(wf_path, "r", encoding="utf-8") as f:
        wf = json.load(f)
    wf.pop("_meta", None)
    return wf


def enhance_prompt(prompt_text: str, model_key: str) -> str:
    """Add model-specific photorealism keywords if not already present."""
    suffix = MODELS[model_key]["prompt_suffix"]
    if not suffix:
        return prompt_text
    lower = prompt_text.lower()
    if any(kw in lower for kw in ["photograph", "35mm", "shot on", "film", "editorial"]):
        return prompt_text
    return prompt_text.rstrip(", ") + suffix


def build_workflow(prompt_text: str, model_key: str = DEFAULT_MODEL,
                   aspect_ratio: str | None = None, seed: int = -1,
                   do_enhance: bool = True) -> dict:
    """Build a ComfyUI workflow dict with the given prompt and model."""
    profile = MODELS[model_key]
    wf = load_workflow_template(model_key)

    if aspect_ratio is None:
        aspect_ratio = profile["default_aspect"]

    w, h = profile["aspects"].get(aspect_ratio, profile["aspects"][profile["default_aspect"]])

    if seed == -1:
        seed = random.randint(0, 2**32 - 1)

    final_prompt = enhance_prompt(prompt_text, model_key) if do_enhance else prompt_text
    wf_type = profile["type"]

    if wf_type == "checkpoint":
        wf["6"]["inputs"]["text"] = final_prompt
        if profile["negative"]:
            wf["7"]["inputs"]["text"] = profile["negative"]
        wf["5"]["inputs"]["width"] = w
        wf["5"]["inputs"]["height"] = h
        wf["3"]["inputs"]["seed"] = seed

    elif wf_type == "flux_gguf":
        wf["3"]["inputs"]["text"] = final_prompt
        wf["4"]["inputs"]["width"] = w
        wf["4"]["inputs"]["height"] = h
        wf["5"]["inputs"]["seed"] = seed

    return wf


def queue_prompt(workflow: dict) -> tuple[str, str]:
    """Send a prompt to ComfyUI and return (prompt_id, client_id)."""
    client_id = str(uuid.uuid4())
    payload = {"prompt": workflow, "client_id": client_id}
    resp = httpx.post(f"{COMFYUI_URL}/prompt", json=payload, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    return data["prompt_id"], client_id


def wait_for_completion(prompt_id: str, timeout: int = 300) -> tuple[str, str | None]:
    """Poll ComfyUI history until prompt completes or times out.

    Returns:
        ("completed", None) on success
        ("error", detail_str) on ComfyUI error
        ("timeout", None) if timeout exceeded
    """
    start = time.time()
    while time.time() - start < timeout:
        try:
            r = httpx.get(f"{COMFYUI_URL}/history/{prompt_id}", timeout=5)
            data = r.json()
            if data and prompt_id in data:
                entry = data[prompt_id]
                status = entry.get("status", {})
                if status.get("completed"):
                    return ("completed", None)
                if status.get("status_str") == "error":
                    # Extract error details from ComfyUI status messages
                    messages = status.get("messages", [])
                    detail = "; ".join(
                        str(m[1].get("message", m[1])) if isinstance(m, list) and len(m) > 1 else str(m)
                        for m in messages
                        if isinstance(m, list) and len(m) > 1 and isinstance(m[1], dict) and m[1].get("message")
                    ) or "ComfyUI execution error (no detail)"
                    return ("error", detail)
        except httpx.RequestError:
            pass
        time.sleep(3)
    return ("timeout", None)


def get_output_images(prompt_id: str) -> list[dict]:
    """Fetch output image info from ComfyUI history."""
    resp = httpx.get(f"{COMFYUI_URL}/history/{prompt_id}", timeout=10)
    resp.raise_for_status()
    history = resp.json()
    images = []
    outputs = history.get(prompt_id, {}).get("outputs", {})
    for node_id, node_out in outputs.items():
        for img in node_out.get("images", []):
            images.append(img)
    return images


def download_image_bytes(image_info: dict) -> bytes:
    """Download a generated image from ComfyUI as bytes."""
    params = {
        "filename": image_info["filename"],
        "subfolder": image_info.get("subfolder", ""),
        "type": image_info.get("type", "output"),
    }
    resp = httpx.get(f"{COMFYUI_URL}/view", params=params, timeout=30)
    resp.raise_for_status()
    return resp.content


MAX_UPLOAD_SIZE = 50 * 1024 * 1024  # 50MB per image


def validate_image_bytes(image_bytes: bytes, label: str = "image") -> None:
    """Validate uploaded image bytes — size and basic format check."""
    if len(image_bytes) > MAX_UPLOAD_SIZE:
        raise HTTPException(413, f"{label} too large: {len(image_bytes)/(1024*1024):.1f}MB (max 50MB)")
    if len(image_bytes) < 100:
        raise HTTPException(400, f"{label} too small ({len(image_bytes)} bytes) — likely corrupt")
    # Check magic bytes for common image formats
    if not (image_bytes[:8] == b'\x89PNG\r\n\x1a\n'  # PNG
            or image_bytes[:2] == b'\xff\xd8'  # JPEG
            or image_bytes[:4] == b'RIFF'  # WebP
            or image_bytes[:3] == b'GIF'):  # GIF
        log.warning(f"{label}: unrecognized format (first bytes: {image_bytes[:8].hex()})")
        # Don't reject — ComfyUI may still handle it


def get_system_diagnostics() -> dict:
    """Get ComfyUI system stats for diagnostics."""
    try:
        r = httpx.get(f"{COMFYUI_URL}/system_stats", timeout=5)
        r.raise_for_status()
        data = r.json()
        device = data.get("devices", [{}])[0]
        return {
            "comfyui_version": data.get("system", {}).get("comfyui_version"),
            "ram_free_gb": round(data.get("system", {}).get("ram_free", 0) / 1e9, 1),
            "vram_total_gb": round(device.get("vram_total", 0) / 1e9, 1),
            "vram_free_gb": round(device.get("vram_free", 0) / 1e9, 1),
            "gpu": device.get("name", "unknown"),
        }
    except Exception as e:
        return {"error": str(e)}


def upload_image_to_comfyui(image_bytes: bytes, filename: str) -> str:
    """Upload an image to ComfyUI's input folder. Returns the stored filename."""
    validate_image_bytes(image_bytes, filename)
    files = {"image": (filename, io.BytesIO(image_bytes), "image/png")}
    resp = httpx.post(f"{COMFYUI_URL}/upload/image", files=files, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    return data.get("name", filename)


def build_img2img_workflow(input_filename: str, prompt_text: str, model_key: str = DEFAULT_MODEL,
                           aspect_ratio: str | None = None, seed: int = -1,
                           strength: float = 0.6, do_enhance: bool = True,
                           override_width: int | None = None, override_height: int | None = None) -> dict:
    """Build an img2img workflow — loads input image, encodes to latent, denoises with prompt.

    If override_width/override_height are provided, use those instead of aspect_ratio.
    This preserves original image dimensions (e.g. in faceswap pipeline cleanup).
    """
    profile = MODELS[model_key]
    wf_path = WORKFLOWS_DIR / "juggernaut_img2img.json"
    with open(wf_path, "r", encoding="utf-8") as f:
        wf = json.load(f)
    wf.pop("_meta", None)

    if override_width is not None and override_height is not None:
        w, h = override_width, override_height
    else:
        if aspect_ratio is None:
            aspect_ratio = profile["default_aspect"]
        w, h = profile["aspects"].get(aspect_ratio, profile["aspects"][profile["default_aspect"]])

    if seed == -1:
        seed = random.randint(0, 2**32 - 1)

    final_prompt = enhance_prompt(prompt_text, model_key) if do_enhance else prompt_text

    # Set input image filename
    wf["50"]["inputs"]["image"] = input_filename
    # Set scale dimensions
    wf["51"]["inputs"]["width"] = w
    wf["51"]["inputs"]["height"] = h
    # Set prompt
    wf["6"]["inputs"]["text"] = final_prompt
    # Set negative
    if profile["negative"]:
        wf["7"]["inputs"]["text"] = profile["negative"]
    # Set KSampler params
    wf["3"]["inputs"]["seed"] = seed
    wf["3"]["inputs"]["denoise"] = strength

    return wf


def build_faceswap_workflow(source_filename: str, target_filename: str,
                            face_restore: str = "codeformer-v0.1.0.pth",
                            restore_visibility: float = 0.85,
                            codeformer_weight: float = 0.7,
                            face_boost: bool = True) -> dict:
    """Build a faceswap workflow — swaps source face onto target image using ReActor."""
    wf_path = WORKFLOWS_DIR / "faceswap.json"
    with open(wf_path, "r", encoding="utf-8") as f:
        wf = json.load(f)
    wf.pop("_meta", None)

    wf["1"]["inputs"]["image"] = source_filename
    wf["2"]["inputs"]["image"] = target_filename

    # Face restoration on the swapped result
    wf["3"]["inputs"]["face_restore_model"] = face_restore
    wf["3"]["inputs"]["face_restore_visibility"] = restore_visibility
    wf["3"]["inputs"]["codeformer_weight"] = codeformer_weight

    # Face boost (pre-swap enhancement)
    wf["5"]["inputs"]["enabled"] = face_boost
    wf["5"]["inputs"]["codeformer_weight"] = codeformer_weight

    return wf


def build_targeted_faceswap_workflow(source_filename: str, target_filename: str,
                                     target_face_index: str = "0",
                                     source_face_index: str = "0",
                                     face_restore: str = "codeformer-v0.1.0.pth",
                                     restore_visibility: float = 0.85,
                                     codeformer_weight: float = 0.7,
                                     face_boost: bool = True) -> dict:
    """Build a targeted faceswap workflow — swap source face onto a specific face
    in a multi-face target image using ReActor.

    Args:
        target_face_index: Comma-separated indices of faces in the target to replace.
            e.g. "0" = first face, "1" = second face, "0,2" = first and third.
        source_face_index: Which face in the source image to use (usually "0").
    """
    wf_path = WORKFLOWS_DIR / "faceswap_targeted.json"
    with open(wf_path, "r", encoding="utf-8") as f:
        wf = json.load(f)
    wf.pop("_meta", None)

    wf["1"]["inputs"]["image"] = source_filename
    wf["2"]["inputs"]["image"] = target_filename

    # Target face selection — the key differentiator from basic faceswap
    wf["3"]["inputs"]["input_faces_index"] = target_face_index
    wf["3"]["inputs"]["source_faces_index"] = source_face_index

    # Face restoration on the swapped result
    wf["3"]["inputs"]["face_restore_model"] = face_restore
    wf["3"]["inputs"]["face_restore_visibility"] = restore_visibility
    wf["3"]["inputs"]["codeformer_weight"] = codeformer_weight

    # Face boost (pre-swap enhancement)
    wf["5"]["inputs"]["enabled"] = face_boost
    wf["5"]["inputs"]["codeformer_weight"] = codeformer_weight

    return wf


def build_liveportrait_workflow(portrait_filename: str,
                                smile: float = 0.0,
                                blink: float = 0.0,
                                eyebrow: float = 0.0,
                                wink: float = 0.0,
                                pupil_x: float = 0.0,
                                pupil_y: float = 0.0,
                                aaa: float = 0.0,
                                eee: float = 0.0,
                                woo: float = 0.0,
                                rotate_pitch: float = 0.0,
                                rotate_yaw: float = 0.0,
                                rotate_roll: float = 0.0,
                                crop_factor: float = 1.7) -> dict:
    """Build a LivePortrait expression editor workflow.

    Takes a portrait photo and applies facial expression changes.
    Models auto-download (~635MB) on first run.
    """
    wf_path = WORKFLOWS_DIR / "liveportrait_expression.json"
    with open(wf_path, "r", encoding="utf-8") as f:
        wf = json.load(f)
    wf.pop("_meta", None)

    wf["1"]["inputs"]["image"] = portrait_filename

    editor = wf["2"]["inputs"]
    editor["smile"] = max(-0.3, min(1.3, smile))
    editor["blink"] = max(-20, min(5, blink))
    editor["eyebrow"] = max(-10, min(15, eyebrow))
    editor["wink"] = max(0, min(25, wink))
    editor["pupil_x"] = max(-15, min(15, pupil_x))
    editor["pupil_y"] = max(-15, min(15, pupil_y))
    editor["aaa"] = max(-30, min(120, aaa))
    editor["eee"] = max(-20, min(15, eee))
    editor["woo"] = max(-20, min(15, woo))
    editor["rotate_pitch"] = max(-20, min(20, rotate_pitch))
    editor["rotate_yaw"] = max(-20, min(20, rotate_yaw))
    editor["rotate_roll"] = max(-20, min(20, rotate_roll))
    editor["crop_factor"] = max(1.5, min(2.5, crop_factor))

    return wf


def build_style_transfer_workflow(style_filename: str, prompt_text: str,
                                  aspect_ratio: str = "1:1",
                                  seed: int = -1,
                                  style_weight: float = 0.85,
                                  do_enhance: bool = True) -> dict:
    """Build an IP-Adapter style transfer workflow — generate a new image in the style of a reference."""
    wf_path = WORKFLOWS_DIR / "ipadapter_style.json"
    with open(wf_path, "r", encoding="utf-8") as f:
        wf = json.load(f)
    wf.pop("_meta", None)

    w, h = SDXL_ASPECTS.get(aspect_ratio, SDXL_ASPECTS["1:1"])

    if seed == -1:
        seed = random.randint(0, 2**32 - 1)

    final_prompt = enhance_prompt(prompt_text, "juggernaut") if do_enhance else prompt_text

    # Style reference image
    wf["4"]["inputs"]["image"] = style_filename
    # Text prompt
    wf["5"]["inputs"]["text"] = final_prompt
    # Latent size
    wf["8"]["inputs"]["width"] = w
    wf["8"]["inputs"]["height"] = h
    # Sampler seed
    wf["9"]["inputs"]["seed"] = seed
    # IP-Adapter style weight (0.0=ignore ref, 1.0=copy ref exactly)
    wf["7"]["inputs"]["weight"] = style_weight

    return wf


def build_restyle_workflow(style_filename: str, input_filename: str,
                           prompt_text: str = "a photograph",
                           seed: int = -1,
                           style_weight: float = 0.85,
                           strength: float = 0.65,
                           do_enhance: bool = False) -> dict:
    """Build an IP-Adapter restyle workflow — apply a reference style to an existing photo."""
    wf_path = WORKFLOWS_DIR / "ipadapter_restyle.json"
    with open(wf_path, "r", encoding="utf-8") as f:
        wf = json.load(f)
    wf.pop("_meta", None)

    if seed == -1:
        seed = random.randint(0, 2**32 - 1)

    # Style reference image
    wf["4"]["inputs"]["image"] = style_filename
    # Input image to restyle
    wf["5"]["inputs"]["image"] = input_filename
    # Text prompt
    wf["8"]["inputs"]["text"] = prompt_text if not do_enhance else enhance_prompt(prompt_text, "juggernaut")
    # Sampler params
    wf["11"]["inputs"]["seed"] = seed
    wf["11"]["inputs"]["denoise"] = strength
    # IP-Adapter style weight
    wf["10"]["inputs"]["weight"] = style_weight

    return wf


ENHANCED_WORKFLOW_MAP = {
    "juggernaut": "juggernaut_txt2img_enhanced.json",
    "realvis": "realvis_lightning_enhanced.json",
}


def build_enhanced_workflow(prompt_text: str, model_key: str = DEFAULT_MODEL,
                            aspect_ratio: str | None = None, seed: int = -1,
                            do_enhance: bool = True) -> dict:
    """Build an enhanced workflow with FaceDetailer + 4x-UltraSharp upscale.

    Supports juggernaut and realvis models. Falls back to standard workflow for flux.
    """
    if model_key not in ENHANCED_WORKFLOW_MAP:
        log.warning(f"No enhanced workflow for '{model_key}', falling back to standard")
        return build_workflow(prompt_text, model_key, aspect_ratio, seed, do_enhance)

    profile = MODELS[model_key]
    wf_path = WORKFLOWS_DIR / ENHANCED_WORKFLOW_MAP[model_key]
    with open(wf_path, "r", encoding="utf-8") as f:
        wf = json.load(f)
    wf.pop("_meta", None)

    if aspect_ratio is None:
        aspect_ratio = profile["default_aspect"]

    w, h = profile["aspects"].get(aspect_ratio, profile["aspects"][profile["default_aspect"]])

    if seed == -1:
        seed = random.randint(0, 2**32 - 1)

    final_prompt = enhance_prompt(prompt_text, model_key) if do_enhance else prompt_text

    # Set prompt and negative
    wf["6"]["inputs"]["text"] = final_prompt
    if profile["negative"]:
        wf["7"]["inputs"]["text"] = profile["negative"]
    # Set latent dimensions
    wf["5"]["inputs"]["width"] = w
    wf["5"]["inputs"]["height"] = h
    # Set KSampler seed
    wf["3"]["inputs"]["seed"] = seed
    # Set FaceDetailer seed to match
    wf["22"]["inputs"]["seed"] = seed

    return wf


def build_enhanced_faceswap_workflow(source_filename: str, target_filename: str,
                                      face_restore: str = "codeformer-v0.1.0.pth",
                                      restore_visibility: float = 0.85,
                                      codeformer_weight: float = 0.7,
                                      face_boost: bool = True) -> dict:
    """Build an enhanced faceswap workflow with 4x-UltraSharp upscale (net 2x resolution)."""
    wf_path = WORKFLOWS_DIR / "faceswap_enhanced.json"
    with open(wf_path, "r", encoding="utf-8") as f:
        wf = json.load(f)
    wf.pop("_meta", None)

    wf["1"]["inputs"]["image"] = source_filename
    wf["2"]["inputs"]["image"] = target_filename

    wf["3"]["inputs"]["face_restore_model"] = face_restore
    wf["3"]["inputs"]["face_restore_visibility"] = restore_visibility
    wf["3"]["inputs"]["codeformer_weight"] = codeformer_weight

    wf["5"]["inputs"]["enabled"] = face_boost
    wf["5"]["inputs"]["codeformer_weight"] = codeformer_weight

    return wf


def post_to_discord_webhook(image_bytes: bytes, filename: str, caption: str) -> dict | None:
    """POST image to Discord webhook (best-effort). Returns Discord message data or None."""
    if not DISCORD_WEBHOOK_URL:
        log.warning("DISCORD_WEBHOOK_URL not set, skipping webhook post")
        return None

    try:
        url = DISCORD_WEBHOOK_URL + "?wait=true"
        files = {"file": (filename, io.BytesIO(image_bytes), "image/png")}
        data = {"content": caption}

        resp = httpx.post(url, data=data, files=files, timeout=30)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        log.warning(f"Discord webhook failed (non-fatal): {e}")
        return None


# ── FastAPI App ───────────────────────────────────────────────────
app = FastAPI(title="ComfyUI Bridge", version="1.0")


@app.on_event("startup")
async def startup_check():
    """Wait for ComfyUI then verify node availability."""
    log.info(f"Bridge starting — ComfyUI target: {COMFYUI_URL}")
    for i in range(15):
        try:
            r = httpx.get(f"{COMFYUI_URL}/system_stats", timeout=3)
            r.raise_for_status()
            log.info("ComfyUI reachable, checking nodes...")
            await check_node_availability()
            return
        except Exception:
            if i < 14:
                await asyncio.sleep(1)
    log.warning("ComfyUI not reachable at startup — node check deferred")


@app.get("/health")
async def health():
    """Check if ComfyUI is reachable + report capability status."""
    try:
        r = httpx.get(f"{COMFYUI_URL}/system_stats", timeout=5)
        r.raise_for_status()
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content={"status": "error", "detail": f"ComfyUI unreachable: {e}"}
        )

    # Re-check nodes if not yet checked
    if not _node_status or "error" in _node_status:
        await check_node_availability()

    missing = []
    capabilities = {}
    for cap, info in _node_status.items():
        if cap == "error":
            continue
        capabilities[cap] = info["available"]
        if not info["available"]:
            missing.extend(info["missing"])

    status = "ok" if not missing else "degraded"
    result = {"status": status, "comfyui": "reachable", "capabilities": capabilities}
    if missing:
        result["missing_nodes"] = missing
    return result


@app.get("/capabilities")
async def capabilities():
    """Full node availability breakdown per capability."""
    if not _node_status or "error" in _node_status:
        await check_node_availability()
    if "error" in _node_status:
        return {"status": "error", "detail": _node_status["error"]}
    return {"status": "ok", "capabilities": _node_status}


@app.get("/diagnostics")
async def diagnostics():
    """Full system diagnostics — GPU, VRAM, disk, queue, generation stats.
    Use this endpoint to debug issues from any machine on the LAN."""
    diag = get_system_diagnostics()

    # Check if ComfyUI queue has pending items
    try:
        q = httpx.get(f"{COMFYUI_URL}/queue", timeout=5).json()
        diag["queue_pending"] = len(q.get("queue_pending", []))
        diag["queue_running"] = len(q.get("queue_running", []))
    except Exception:
        diag["queue_pending"] = "unknown"
        diag["queue_running"] = "unknown"

    # Generation lock status
    diag["generation_lock_available"] = not generation_lock.locked()

    # Check workflow files
    wf_files = list(WORKFLOWS_DIR.glob("*.json"))
    diag["workflow_count"] = len(wf_files)
    diag["workflows"] = [f.stem for f in wf_files]

    # DB stats
    try:
        conn = sqlite3.connect(str(EXPERIMENTS_DB))
        total = conn.execute("SELECT COUNT(*) FROM generations").fetchone()[0]
        recent = conn.execute(
            "SELECT COUNT(*) FROM generations WHERE created_at > datetime('now', '-1 hour')"
        ).fetchone()[0]
        errors = conn.execute(
            "SELECT COUNT(*) FROM generations WHERE status='error'"
        ).fetchone()[0]
        conn.close()
        diag["experiments_total"] = total
        diag["experiments_last_hour"] = recent
        diag["experiments_errors"] = errors
    except Exception:
        diag["experiments_db"] = "unavailable"

    # VRAM warning
    vram_free = diag.get("vram_free_gb", 0)
    if isinstance(vram_free, (int, float)) and vram_free < 2.0:
        diag["warning"] = f"Low VRAM: {vram_free}GB free. Heavy models (FLUX) may fail."

    return diag


@app.get("/models")
async def list_models():
    """List available models and their descriptions."""
    return {
        key: {"name": m["name"], "best_for": m["best_for"]}
        for key, m in MODELS.items()
    }


@app.post("/generate")
async def generate(req: GenerateRequest):
    """Generate an image via ComfyUI and post it to Discord."""
    if req.model not in MODELS:
        raise HTTPException(400, f"Unknown model '{req.model}'. Choose from: {list(MODELS.keys())}")

    profile = MODELS[req.model]

    if req.aspect_ratio not in profile["aspects"]:
        raise HTTPException(400, f"Invalid aspect_ratio '{req.aspect_ratio}'. Choose from: {list(profile['aspects'].keys())}")

    if generation_lock.locked():
        return JSONResponse(status_code=429, content={"error": "Generation in progress, try again in a few seconds"})

    async with generation_lock:
        gen_start = time.time()
        log.info(f"Generating: model={req.model}, aspect={req.aspect_ratio}, prompt={req.prompt[:80]}...")

        # Build workflow and queue
        try:
            if req.enhanced:
                workflow = build_enhanced_workflow(
                    req.prompt,
                    model_key=req.model,
                    aspect_ratio=req.aspect_ratio,
                    seed=req.seed,
                    do_enhance=req.enhance,
                )
            else:
                workflow = build_workflow(
                    req.prompt,
                    model_key=req.model,
                    aspect_ratio=req.aspect_ratio,
                    seed=req.seed,
                    do_enhance=req.enhance,
                )
            prompt_id, client_id = queue_prompt(workflow)
        except Exception as e:
            log.error(f"Failed to queue prompt: {e}")
            raise HTTPException(502, f"Failed to queue prompt: {e}")

        log.info(f"Queued prompt_id={prompt_id[:8]}... waiting for completion")

        # Wait for completion (non-blocking — runs in thread so /health stays responsive)
        timeout = profile["timeout"]
        status, detail = await asyncio.to_thread(wait_for_completion, prompt_id, timeout)
        if status == "timeout":
            raise HTTPException(504, f"Generation timed out after {timeout}s")
        if status == "error":
            raise HTTPException(502, f"ComfyUI error: {detail}")

        # Get output images
        images = get_output_images(prompt_id)
        if not images:
            raise HTTPException(500, "No output images returned from ComfyUI")

        # Download image bytes
        image_bytes = download_image_bytes(images[0])
        filename = images[0]["filename"]
        gen_time = round(time.time() - gen_start, 1)
        log.info(f"Downloaded image: {filename} ({len(image_bytes)} bytes, {gen_time}s)")

        # Log to experiments DB
        w, h = profile["aspects"].get(req.aspect_ratio, profile["aspects"][profile["default_aspect"]])
        log_generation(
            prompt_id=prompt_id, mode="txt2img", model=req.model,
            prompt=req.prompt, seed=req.seed, aspect_ratio=req.aspect_ratio,
            enhanced=req.enhanced, params={"enhance_prompt": req.enhance},
            generation_time_s=gen_time, output_filename=filename,
            output_size_bytes=len(image_bytes), output_width=w, output_height=h,
        )

        # Post to Discord
        enhanced_tag = " [ENHANCED]" if req.enhanced else ""
        caption = f"**{req.prompt}**{enhanced_tag}\n`{profile['name']}` | `{req.aspect_ratio}` | seed `{req.seed}` | `{gen_time}s`"
        discord_result = post_to_discord_webhook(image_bytes, filename, caption)

        result = {
            "status": "ok",
            "prompt_id": prompt_id,
            "model": req.model,
            "filename": filename,
            "size_bytes": len(image_bytes),
            "enhanced": req.enhanced,
            "generation_time_s": gen_time,
        }

        if discord_result:
            # Extract CDN URL from Discord response
            attachments = discord_result.get("attachments", [])
            if attachments:
                result["discord_url"] = attachments[0].get("url", "")
            result["discord_posted"] = True
        else:
            result["discord_posted"] = False

        log.info(f"Done: {filename}, discord_posted={result.get('discord_posted')}")
        return result


@app.post("/img2img")
async def img2img(
    image: UploadFile = File(...),
    prompt: str = Form(...),
    strength: float = Form(0.6),
    model: str = Form(DEFAULT_MODEL),
    aspect_ratio: str = Form("1:1"),
    seed: int = Form(-1),
    enhance: bool = Form(True),
):
    """img2img — send an image + prompt, get a modified version back."""
    if model not in MODELS:
        raise HTTPException(400, f"Unknown model '{model}'. Choose from: {list(MODELS.keys())}")

    profile = MODELS[model]
    if aspect_ratio not in profile["aspects"]:
        raise HTTPException(400, f"Invalid aspect_ratio '{aspect_ratio}'. Choose from: {list(profile['aspects'].keys())}")

    if not 0.0 < strength <= 1.0:
        raise HTTPException(400, "strength must be between 0.0 (exclusive) and 1.0 (inclusive)")

    if generation_lock.locked():
        return JSONResponse(status_code=429, content={"error": "Generation in progress, try again in a few seconds"})

    # Read upload before acquiring lock (I/O bound, not ComfyUI bound)
    try:
        image_bytes = await image.read()
    except Exception as e:
        raise HTTPException(400, f"Failed to read uploaded image: {e}")

    async with generation_lock:
        gen_start = time.time()
        log.info(f"img2img: model={model}, strength={strength}, prompt={prompt[:80]}...")

        # Upload input image to ComfyUI
        try:
            input_filename = upload_image_to_comfyui(image_bytes, image.filename or "input.png")
        except Exception as e:
            log.error(f"Failed to upload image: {e}")
            raise HTTPException(502, f"Failed to upload image to ComfyUI: {e}")

        # Build workflow and queue
        try:
            workflow = build_img2img_workflow(
                input_filename, prompt, model_key=model,
                aspect_ratio=aspect_ratio, seed=seed,
                strength=strength, do_enhance=enhance,
            )
            prompt_id, client_id = queue_prompt(workflow)
        except Exception as e:
            log.error(f"Failed to queue img2img: {e}")
            raise HTTPException(502, f"Failed to queue prompt: {e}")

        log.info(f"Queued img2img prompt_id={prompt_id[:8]}... waiting")

        timeout = profile["timeout"]
        status, detail = await asyncio.to_thread(wait_for_completion, prompt_id, timeout)
        if status == "timeout":
            raise HTTPException(504, f"Generation timed out after {timeout}s")
        if status == "error":
            raise HTTPException(502, f"ComfyUI error: {detail}")

        images = get_output_images(prompt_id)
        if not images:
            raise HTTPException(500, "No output images returned from ComfyUI")

        out_bytes = download_image_bytes(images[0])
        filename = images[0]["filename"]
        gen_time = round(time.time() - gen_start, 1)
        log.info(f"img2img done: {filename} ({len(out_bytes)} bytes, {gen_time}s)")

        log_generation(
            prompt_id=prompt_id, mode="img2img", model=model, prompt=prompt,
            seed=seed, aspect_ratio=aspect_ratio, enhanced=False,
            params={"strength": strength, "enhance_prompt": enhance},
            generation_time_s=gen_time, output_filename=filename,
            output_size_bytes=len(out_bytes),
        )

        caption = f"**img2img: {prompt}**\n`{profile['name']}` | strength `{strength}` | `{aspect_ratio}` | `{gen_time}s`"
        discord_result = post_to_discord_webhook(out_bytes, filename, caption)

        result = {
            "status": "ok",
            "prompt_id": prompt_id,
            "model": model,
            "filename": filename,
            "size_bytes": len(out_bytes),
        }
        if discord_result:
            attachments = discord_result.get("attachments", [])
            if attachments:
                result["discord_url"] = attachments[0].get("url", "")
            result["discord_posted"] = True
        else:
            result["discord_posted"] = False

        return result


@app.post("/faceswap")
async def faceswap(
    source_face: UploadFile = File(...),
    target_image: UploadFile = File(...),
    face_restore: str = Form("codeformer-v0.1.0.pth"),
    restore_visibility: float = Form(0.85),
    codeformer_weight: float = Form(0.7),
    face_boost: bool = Form(True),
    enhanced: bool = Form(False),
):
    """Faceswap — swap source face onto target image using ReActor."""
    # Pre-flight: verify ReActor node is available before wasting time
    try:
        r = httpx.get(f"{COMFYUI_URL}/object_info/ReActorFaceSwap", timeout=10)
        if r.status_code != 200 or "ReActorFaceSwap" not in r.json():
            log.error("ReActorFaceSwap node not available in ComfyUI")
            return JSONResponse(
                status_code=503,
                content={"error": "ReActor node unavailable — restart ComfyUI Desktop"}
            )
    except Exception as e:
        log.error(f"Pre-flight node check failed: {e}")
        return JSONResponse(
            status_code=503,
            content={"error": f"Cannot verify ReActor node availability: {e}"}
        )

    if generation_lock.locked():
        return JSONResponse(status_code=429, content={"error": "Generation in progress, try again in a few seconds"})

    # Read uploads before acquiring lock
    try:
        source_bytes = await source_face.read()
        target_bytes = await target_image.read()
    except Exception as e:
        raise HTTPException(400, f"Failed to read uploaded images: {e}")

    async with generation_lock:
        gen_start = time.time()
        log.info(f"faceswap: restore={face_restore}, visibility={restore_visibility}, "
                 f"codeformer_weight={codeformer_weight}, boost={face_boost}, enhanced={enhanced}")

        # Upload both images to ComfyUI
        try:
            source_filename = upload_image_to_comfyui(source_bytes, source_face.filename or "source_face.png")
            target_filename = upload_image_to_comfyui(target_bytes, target_image.filename or "target_image.png")
        except Exception as e:
            log.error(f"Failed to upload images: {e}")
            raise HTTPException(502, f"Failed to upload images to ComfyUI: {e}")

        # Build workflow and queue
        try:
            builder = build_enhanced_faceswap_workflow if enhanced else build_faceswap_workflow
            workflow = builder(
                source_filename, target_filename,
                face_restore=face_restore,
                restore_visibility=restore_visibility,
                codeformer_weight=codeformer_weight,
                face_boost=face_boost,
            )
            prompt_id, client_id = queue_prompt(workflow)
        except Exception as e:
            log.error(f"Failed to queue faceswap: {e}")
            raise HTTPException(502, f"Failed to queue prompt: {e}")

        log.info(f"Queued faceswap prompt_id={prompt_id[:8]}... waiting")

        status, detail = await asyncio.to_thread(wait_for_completion, prompt_id, 300)
        if status == "timeout":
            raise HTTPException(504, "Faceswap timed out after 300s")
        if status == "error":
            raise HTTPException(502, f"Faceswap ComfyUI error: {detail}")

        images = get_output_images(prompt_id)
        if not images:
            raise HTTPException(500, "No output images returned from ComfyUI")

        out_bytes = download_image_bytes(images[0])
        filename = images[0]["filename"]
        gen_time = round(time.time() - gen_start, 1)
        log.info(f"faceswap done: {filename} ({len(out_bytes)} bytes, {gen_time}s)")

        log_generation(
            prompt_id=prompt_id, mode="faceswap", model="reactor", prompt=None,
            seed=None, aspect_ratio=None, enhanced=enhanced,
            params={"face_restore": face_restore, "restore_visibility": restore_visibility,
                    "codeformer_weight": codeformer_weight, "face_boost": face_boost},
            generation_time_s=gen_time, output_filename=filename,
            output_size_bytes=len(out_bytes),
        )

        enhanced_tag = " [ENHANCED]" if enhanced else ""
        caption = f"**Faceswap result**{enhanced_tag} | `{gen_time}s`"
        discord_result = post_to_discord_webhook(out_bytes, filename, caption)

        result = {
            "status": "ok",
            "prompt_id": prompt_id,
            "filename": filename,
            "size_bytes": len(out_bytes),
            "enhanced": enhanced,
        }
        if discord_result:
            attachments = discord_result.get("attachments", [])
            if attachments:
                result["discord_url"] = attachments[0].get("url", "")
            result["discord_posted"] = True
        else:
            result["discord_posted"] = False

        return result


@app.post("/faceswap/targeted")
async def faceswap_targeted(
    source_face: UploadFile = File(...),
    target_image: UploadFile = File(...),
    target_face_index: str = Form("0"),
    source_face_index: str = Form("0"),
    face_restore: str = Form("codeformer-v0.1.0.pth"),
    restore_visibility: float = Form(0.85),
    codeformer_weight: float = Form(0.7),
    face_boost: bool = Form(True),
):
    """Targeted faceswap — swap source face onto a specific face in a multi-face target image.

    target_face_index: Which face(s) in the target to replace. Comma-separated.
        "0" = first detected face, "1" = second, "0,2" = first and third.
        Face detection order is left-to-right by default (retinaface_resnet50).
    source_face_index: Which face in the source image to use (usually "0").
    """
    # Pre-flight: verify ReActor node is available
    try:
        r = httpx.get(f"{COMFYUI_URL}/object_info/ReActorFaceSwap", timeout=10)
        if r.status_code != 200 or "ReActorFaceSwap" not in r.json():
            log.error("ReActorFaceSwap node not available in ComfyUI")
            return JSONResponse(
                status_code=503,
                content={"error": "ReActor node unavailable — restart ComfyUI Desktop"}
            )
    except Exception as e:
        log.error(f"Pre-flight node check failed: {e}")
        return JSONResponse(
            status_code=503,
            content={"error": f"Cannot verify ReActor node availability: {e}"}
        )

    # Validate face index format (digits and commas only)
    for idx_str in (target_face_index, source_face_index):
        stripped = idx_str.replace(",", "").replace(" ", "")
        if not stripped.isdigit():
            raise HTTPException(400, f"Invalid face index '{idx_str}'. Use comma-separated integers like '0', '1', '0,2'")

    if generation_lock.locked():
        return JSONResponse(status_code=429, content={"error": "Generation in progress, try again in a few seconds"})

    # Read uploads before acquiring lock
    try:
        source_bytes = await source_face.read()
        target_bytes = await target_image.read()
    except Exception as e:
        raise HTTPException(400, f"Failed to read uploaded images: {e}")

    async with generation_lock:
        gen_start = time.time()
        log.info(f"targeted faceswap: target_face={target_face_index}, source_face={source_face_index}, "
                 f"restore={face_restore}, visibility={restore_visibility}, "
                 f"codeformer_weight={codeformer_weight}, boost={face_boost}")

        # Upload both images to ComfyUI
        try:
            source_filename = upload_image_to_comfyui(source_bytes, source_face.filename or "source_face.png")
            target_filename = upload_image_to_comfyui(target_bytes, target_image.filename or "target_image.png")
        except Exception as e:
            log.error(f"Failed to upload images: {e}")
            raise HTTPException(502, f"Failed to upload images to ComfyUI: {e}")

        # Build workflow and queue
        try:
            workflow = build_targeted_faceswap_workflow(
                source_filename, target_filename,
                target_face_index=target_face_index,
                source_face_index=source_face_index,
                face_restore=face_restore,
                restore_visibility=restore_visibility,
                codeformer_weight=codeformer_weight,
                face_boost=face_boost,
            )
            prompt_id, client_id = queue_prompt(workflow)
        except Exception as e:
            log.error(f"Failed to queue targeted faceswap: {e}")
            raise HTTPException(502, f"Failed to queue prompt: {e}")

        log.info(f"Queued targeted faceswap prompt_id={prompt_id[:8]}... waiting")

        status, detail = await asyncio.to_thread(wait_for_completion, prompt_id, 300)
        if status == "timeout":
            raise HTTPException(504, "Targeted faceswap timed out after 300s")
        if status == "error":
            raise HTTPException(502, f"Targeted faceswap ComfyUI error: {detail}")

        images = get_output_images(prompt_id)
        if not images:
            raise HTTPException(500, "No output images returned from ComfyUI")

        out_bytes = download_image_bytes(images[0])
        filename = images[0]["filename"]
        gen_time = round(time.time() - gen_start, 1)
        log.info(f"targeted faceswap done: {filename} ({len(out_bytes)} bytes, {gen_time}s)")

        log_generation(
            prompt_id=prompt_id, mode="targeted_faceswap", model="reactor", prompt=None,
            seed=None, aspect_ratio=None, enhanced=False,
            params={"target_face_index": target_face_index, "source_face_index": source_face_index,
                    "face_restore": face_restore, "restore_visibility": restore_visibility,
                    "codeformer_weight": codeformer_weight, "face_boost": face_boost},
            generation_time_s=gen_time, output_filename=filename,
            output_size_bytes=len(out_bytes),
        )

        caption = f"**Targeted faceswap** (face index: {target_face_index}) | `{gen_time}s`"
        discord_result = post_to_discord_webhook(out_bytes, filename, caption)

        result = {
            "status": "ok",
            "prompt_id": prompt_id,
            "filename": filename,
            "size_bytes": len(out_bytes),
            "target_face_index": target_face_index,
            "source_face_index": source_face_index,
        }
        if discord_result:
            attachments = discord_result.get("attachments", [])
            if attachments:
                result["discord_url"] = attachments[0].get("url", "")
            result["discord_posted"] = True
        else:
            result["discord_posted"] = False

        return result


@app.post("/faceswap/pipeline")
async def faceswap_pipeline(
    source_face: UploadFile = File(...),
    target_image: UploadFile = File(...),
    cleanup_prompt: str = Form(""),
    cleanup_strength: float = Form(0.40),
    face_restore: str = Form("codeformer-v0.1.0.pth"),
    restore_visibility: float = Form(0.85),
    codeformer_weight: float = Form(0.7),
    face_boost: bool = Form(True),
    enhanced: bool = Form(False),
):
    """Faceswap pipeline — swap face then cleanup with img2img in one call.

    Step 1: ReActor face swap
    Step 2: Juggernaut img2img at cleanup_strength (default 0.40) for natural blending
    """
    # Pre-flight
    try:
        r = httpx.get(f"{COMFYUI_URL}/object_info/ReActorFaceSwap", timeout=10)
        if r.status_code != 200 or "ReActorFaceSwap" not in r.json():
            return JSONResponse(status_code=503, content={"error": "ReActor node unavailable"})
    except Exception as e:
        return JSONResponse(status_code=503, content={"error": f"Cannot verify ReActor: {e}"})

    if generation_lock.locked():
        return JSONResponse(status_code=429, content={"error": "Generation in progress, try again in a few seconds"})

    try:
        source_bytes = await source_face.read()
        target_bytes = await target_image.read()
    except Exception as e:
        raise HTTPException(400, f"Failed to read uploaded images: {e}")

    async with generation_lock:
        pipeline_start = time.time()

        # ── Step 1: Faceswap ──
        log.info(f"faceswap/pipeline step 1: faceswap")
        try:
            source_filename = upload_image_to_comfyui(source_bytes, source_face.filename or "source_face.png")
            target_filename = upload_image_to_comfyui(target_bytes, target_image.filename or "target_image.png")
        except Exception as e:
            raise HTTPException(502, f"Failed to upload images: {e}")

        try:
            builder = build_enhanced_faceswap_workflow if enhanced else build_faceswap_workflow
            swap_workflow = builder(
                source_filename, target_filename,
                face_restore=face_restore,
                restore_visibility=restore_visibility,
                codeformer_weight=codeformer_weight,
                face_boost=face_boost,
            )
            swap_pid, swap_cid = queue_prompt(swap_workflow)
        except Exception as e:
            raise HTTPException(502, f"Failed to queue faceswap: {e}")

        status, detail = await asyncio.to_thread(wait_for_completion, swap_pid, 300)
        if status == "timeout":
            raise HTTPException(504, "Faceswap step timed out")
        if status == "error":
            raise HTTPException(502, f"Faceswap error: {detail}")

        swap_images = get_output_images(swap_pid)
        if not swap_images:
            raise HTTPException(500, "No faceswap output")

        swap_filename = swap_images[0]["filename"]
        swap_time = round(time.time() - pipeline_start, 1)
        log.info(f"faceswap/pipeline step 1 done: {swap_filename} ({swap_time}s)")

        # ── Step 2: img2img cleanup (recoverable — returns swap on failure) ──
        log.info(f"faceswap/pipeline step 2: img2img cleanup (strength={cleanup_strength})")

        try:
            # Download swap result and re-upload to ComfyUI input
            swap_bytes = download_image_bytes(swap_images[0])
            cleanup_input = upload_image_to_comfyui(swap_bytes, f"pipeline_swap_{swap_pid[:8]}.png")

            # Detect swap output dimensions to preserve original aspect ratio
            swap_w, swap_h = None, None
            try:
                from PIL import Image
                img = Image.open(io.BytesIO(swap_bytes))
                swap_w, swap_h = img.size
                log.info(f"faceswap/pipeline: preserving swap dimensions {swap_w}x{swap_h}")
            except Exception as dim_err:
                log.warning(f"faceswap/pipeline: PIL dimension detection failed: {dim_err}")
                # Fallback: read image header directly
                try:
                    import struct
                    if swap_bytes[:8] == b'\x89PNG\r\n\x1a\n':
                        swap_w = struct.unpack('>I', swap_bytes[16:20])[0]
                        swap_h = struct.unpack('>I', swap_bytes[20:24])[0]
                        log.info(f"faceswap/pipeline: preserving swap dimensions {swap_w}x{swap_h} (PNG header)")
                    elif swap_bytes[:2] == b'\xff\xd8':
                        # JPEG: scan for SOF0 marker (0xFFC0)
                        idx = 2
                        while idx < len(swap_bytes) - 9:
                            if swap_bytes[idx] == 0xFF:
                                marker = swap_bytes[idx + 1]
                                if marker == 0xC0 or marker == 0xC2:
                                    swap_h = struct.unpack('>H', swap_bytes[idx+5:idx+7])[0]
                                    swap_w = struct.unpack('>H', swap_bytes[idx+7:idx+9])[0]
                                    log.info(f"faceswap/pipeline: preserving swap dimensions {swap_w}x{swap_h} (JPEG header)")
                                    break
                                length = struct.unpack('>H', swap_bytes[idx+2:idx+4])[0]
                                idx += 2 + length
                            else:
                                idx += 1
                except Exception as hdr_err:
                    log.warning(f"faceswap/pipeline: header fallback failed: {hdr_err}")
            if swap_w is None or swap_h is None:
                log.warning("faceswap/pipeline: could not detect dimensions, cleanup may resize")

            prompt_text = cleanup_prompt or "high quality portrait photography, natural lighting, sharp detail"
            cleanup_workflow = build_img2img_workflow(
                cleanup_input, prompt_text,
                model_key=DEFAULT_MODEL,
                strength=cleanup_strength,
                do_enhance=False,
                override_width=swap_w,
                override_height=swap_h,
            )
            cleanup_pid, cleanup_cid = queue_prompt(cleanup_workflow)

            status, detail = await asyncio.to_thread(wait_for_completion, cleanup_pid, 300)
            if status == "timeout":
                raise Exception("Cleanup step timed out after 300s")
            if status == "error":
                raise Exception(f"Cleanup ComfyUI error: {detail}")

            final_images = get_output_images(cleanup_pid)
            if not final_images:
                raise Exception("No cleanup output images returned")

            out_bytes = download_image_bytes(final_images[0])
            filename = final_images[0]["filename"]
            total_time = round(time.time() - pipeline_start, 1)
            log.info(f"faceswap/pipeline done: {filename} ({total_time}s total)")

            log_generation(
                prompt_id=cleanup_pid, mode="faceswap_pipeline", model="juggernaut", prompt=prompt_text,
                seed=None, aspect_ratio=None, enhanced=enhanced,
                params={"cleanup_strength": cleanup_strength, "swap_time": swap_time,
                        "swap_filename": swap_filename},
                generation_time_s=total_time, output_filename=filename,
                output_size_bytes=len(out_bytes),
            )

            caption = f"**Faceswap Pipeline** | swap `{swap_time}s` + cleanup `{round(total_time-swap_time,1)}s` = `{total_time}s` total"
            discord_result = post_to_discord_webhook(out_bytes, filename, caption)

            result = {
                "status": "ok",
                "prompt_id": cleanup_pid,
                "swap_prompt_id": swap_pid,
                "filename": filename,
                "swap_filename": swap_filename,
                "size_bytes": len(out_bytes),
                "total_time_s": total_time,
                "swap_time_s": swap_time,
                "enhanced": enhanced,
            }
            if discord_result:
                attachments = discord_result.get("attachments", [])
                if attachments:
                    result["discord_url"] = attachments[0].get("url", "")
                result["discord_posted"] = True
            else:
                result["discord_posted"] = False

            return result

        except Exception as cleanup_err:
            # Cleanup failed — return the raw faceswap result instead of losing everything
            log.error(f"faceswap/pipeline cleanup failed: {cleanup_err} — returning raw swap")
            total_time = round(time.time() - pipeline_start, 1)

            # Try to post the raw swap to Discord
            try:
                swap_bytes_for_discord = download_image_bytes(swap_images[0])
                caption = f"**Faceswap Pipeline** (cleanup failed) | swap only `{swap_time}s` | Error: {cleanup_err}"
                discord_result = post_to_discord_webhook(swap_bytes_for_discord, swap_filename, caption)
            except Exception:
                discord_result = None

            log_generation(
                prompt_id=swap_pid, mode="faceswap_pipeline", model="reactor",
                prompt=None, seed=None, aspect_ratio=None, enhanced=enhanced,
                params={"cleanup_failed": str(cleanup_err), "swap_time": swap_time},
                generation_time_s=total_time, output_filename=swap_filename,
                output_size_bytes=len(swap_bytes) if 'swap_bytes' in dir() else 0,
                status="partial",
            )

            result = {
                "status": "partial",
                "detail": f"Faceswap succeeded but cleanup failed: {cleanup_err}",
                "prompt_id": swap_pid,
                "swap_prompt_id": swap_pid,
                "filename": swap_filename,
                "swap_filename": swap_filename,
                "total_time_s": total_time,
                "swap_time_s": swap_time,
                "enhanced": enhanced,
                "cleanup_error": str(cleanup_err),
            }
            if discord_result:
                attachments = discord_result.get("attachments", [])
                if attachments:
                    result["discord_url"] = attachments[0].get("url", "")
                result["discord_posted"] = True
            else:
                result["discord_posted"] = False

            return result


@app.post("/liveportrait")
async def liveportrait(
    portrait: UploadFile = File(...),
    smile: float = Form(0.0),
    blink: float = Form(0.0),
    eyebrow: float = Form(0.0),
    wink: float = Form(0.0),
    pupil_x: float = Form(0.0),
    pupil_y: float = Form(0.0),
    aaa: float = Form(0.0),
    eee: float = Form(0.0),
    woo: float = Form(0.0),
    rotate_pitch: float = Form(0.0),
    rotate_yaw: float = Form(0.0),
    rotate_roll: float = Form(0.0),
    crop_factor: float = Form(1.7),
):
    """LivePortrait Expression Editor — animate facial expressions on any portrait.

    Expression params (all optional, default 0 = no change):
        smile: -0.3 to 1.3 (1.0 = big smile)
        blink: -20 to 5 (negative = close eyes)
        eyebrow: -10 to 15 (positive = raise)
        wink: 0 to 25 (right eye wink)
        pupil_x/y: -15 to 15 (eye direction)
        aaa: -30 to 120 (open mouth wide)
        eee/woo: -20 to 15 (mouth shape)
        rotate_pitch/yaw/roll: -20 to 20 (head rotation)

    Presets for group chat fun:
        Big smile: smile=1.0
        Surprised: aaa=60, eyebrow=10, blink=-5
        Winking: wink=15, smile=0.5
        Suspicious: eyebrow=-5, pupil_x=10, smile=-0.2
        Derp: pupil_x=15, pupil_y=-10, aaa=40, rotate_roll=10
    """
    # Pre-flight
    try:
        r = httpx.get(f"{COMFYUI_URL}/object_info/ExpressionEditor", timeout=10)
        if r.status_code != 200 or "ExpressionEditor" not in r.json():
            return JSONResponse(
                status_code=503,
                content={"error": "LivePortrait/ExpressionEditor node unavailable — restart ComfyUI Desktop after installing the custom node"}
            )
    except Exception as e:
        return JSONResponse(status_code=503, content={"error": f"Cannot verify ExpressionEditor availability: {e}"})

    if generation_lock.locked():
        return JSONResponse(status_code=429, content={"error": "Generation in progress, try again in a few seconds"})

    try:
        portrait_bytes = await portrait.read()
    except Exception as e:
        raise HTTPException(400, f"Failed to read portrait image: {e}")

    async with generation_lock:
        gen_start = time.time()
        log.info(f"liveportrait: smile={smile}, blink={blink}, wink={wink}, aaa={aaa}, "
                 f"eyebrow={eyebrow}, rotate=({rotate_pitch},{rotate_yaw},{rotate_roll})")

        try:
            portrait_filename = upload_image_to_comfyui(portrait_bytes, portrait.filename or "portrait.png")
        except Exception as e:
            raise HTTPException(502, f"Failed to upload portrait: {e}")

        try:
            workflow = build_liveportrait_workflow(
                portrait_filename,
                smile=smile, blink=blink, eyebrow=eyebrow, wink=wink,
                pupil_x=pupil_x, pupil_y=pupil_y,
                aaa=aaa, eee=eee, woo=woo,
                rotate_pitch=rotate_pitch, rotate_yaw=rotate_yaw, rotate_roll=rotate_roll,
                crop_factor=crop_factor,
            )
            prompt_id, client_id = queue_prompt(workflow)
        except Exception as e:
            raise HTTPException(502, f"Failed to queue LivePortrait: {e}")

        log.info(f"Queued liveportrait prompt_id={prompt_id[:8]}...")

        # LivePortrait is fast — 30-60 seconds typically
        status, detail = await asyncio.to_thread(wait_for_completion, prompt_id, 120)
        if status == "timeout":
            raise HTTPException(504, "LivePortrait timed out after 120s")
        if status == "error":
            raise HTTPException(502, f"LivePortrait error: {detail}")

        images = get_output_images(prompt_id)
        if not images:
            raise HTTPException(500, "No output images returned")

        out_bytes = download_image_bytes(images[0])
        filename = images[0]["filename"]
        gen_time = round(time.time() - gen_start, 1)
        log.info(f"liveportrait done: {filename} ({len(out_bytes)} bytes, {gen_time}s)")

        log_generation(
            prompt_id=prompt_id, mode="liveportrait", model="liveportrait", prompt=None,
            seed=None, aspect_ratio=None, enhanced=False,
            params={"smile": smile, "blink": blink, "eyebrow": eyebrow, "wink": wink,
                    "pupil_x": pupil_x, "pupil_y": pupil_y, "aaa": aaa, "eee": eee,
                    "woo": woo, "rotate_pitch": rotate_pitch, "rotate_yaw": rotate_yaw,
                    "rotate_roll": rotate_roll, "crop_factor": crop_factor},
            generation_time_s=gen_time, output_filename=filename,
            output_size_bytes=len(out_bytes),
        )

        # Build a human-readable expression summary
        expr_parts = []
        if smile: expr_parts.append(f"smile={smile}")
        if blink: expr_parts.append(f"blink={blink}")
        if wink: expr_parts.append(f"wink={wink}")
        if aaa: expr_parts.append(f"aaa={aaa}")
        if eyebrow: expr_parts.append(f"eyebrow={eyebrow}")
        expr_str = ", ".join(expr_parts) or "neutral"
        caption = f"**LivePortrait** ({expr_str})"
        discord_result = post_to_discord_webhook(out_bytes, filename, caption)

        result = {
            "status": "ok",
            "prompt_id": prompt_id,
            "filename": filename,
            "size_bytes": len(out_bytes),
        }
        if discord_result:
            attachments = discord_result.get("attachments", [])
            if attachments:
                result["discord_url"] = attachments[0].get("url", "")
            result["discord_posted"] = True
        else:
            result["discord_posted"] = False

        return result


@app.post("/style-transfer")
async def style_transfer(
    style_image: UploadFile = File(...),
    prompt: str = Form(...),
    aspect_ratio: str = Form("1:1"),
    seed: int = Form(-1),
    style_weight: float = Form(0.85),
    enhance: bool = Form(True),
):
    """Style transfer — generate a new image in the style of a reference image.

    style_weight: How strongly to follow the reference style (0.0=ignore, 1.0=copy exactly).
        0.5-0.7 = loose inspiration, 0.8-0.9 = strong match, 1.0 = near-copy.
    """
    if aspect_ratio not in SDXL_ASPECTS:
        raise HTTPException(400, f"Invalid aspect_ratio '{aspect_ratio}'. Choose from: {list(SDXL_ASPECTS.keys())}")

    if not 0.0 <= style_weight <= 1.5:
        raise HTTPException(400, "style_weight must be between 0.0 and 1.5")

    # Pre-flight: verify IP-Adapter nodes
    try:
        r = httpx.get(f"{COMFYUI_URL}/object_info/IPAdapterAdvanced", timeout=10)
        if r.status_code != 200 or "IPAdapterAdvanced" not in r.json():
            return JSONResponse(
                status_code=503,
                content={"error": "IPAdapter nodes unavailable — check custom nodes"}
            )
    except Exception as e:
        return JSONResponse(status_code=503, content={"error": f"Cannot verify IPAdapter availability: {e}"})

    if generation_lock.locked():
        return JSONResponse(status_code=429, content={"error": "Generation in progress, try again in a few seconds"})

    try:
        style_bytes = await style_image.read()
    except Exception as e:
        raise HTTPException(400, f"Failed to read style image: {e}")

    async with generation_lock:
        gen_start = time.time()
        log.info(f"style-transfer: weight={style_weight}, aspect={aspect_ratio}, prompt={prompt[:80]}...")

        try:
            style_filename = upload_image_to_comfyui(style_bytes, style_image.filename or "style_ref.png")
        except Exception as e:
            raise HTTPException(502, f"Failed to upload style image: {e}")

        try:
            workflow = build_style_transfer_workflow(
                style_filename, prompt,
                aspect_ratio=aspect_ratio, seed=seed,
                style_weight=style_weight, do_enhance=enhance,
            )
            prompt_id, client_id = queue_prompt(workflow)
        except Exception as e:
            raise HTTPException(502, f"Failed to queue style transfer: {e}")

        log.info(f"Queued style-transfer prompt_id={prompt_id[:8]}...")

        status, detail = await asyncio.to_thread(wait_for_completion, prompt_id, 300)
        if status == "timeout":
            raise HTTPException(504, "Style transfer timed out after 300s")
        if status == "error":
            raise HTTPException(502, f"Style transfer error: {detail}")

        images = get_output_images(prompt_id)
        if not images:
            raise HTTPException(500, "No output images returned")

        out_bytes = download_image_bytes(images[0])
        filename = images[0]["filename"]
        gen_time = round(time.time() - gen_start, 1)
        log.info(f"style-transfer done: {filename} ({len(out_bytes)} bytes, {gen_time}s)")

        log_generation(
            prompt_id=prompt_id, mode="style_transfer", model="juggernaut+ipadapter",
            prompt=prompt, seed=seed, aspect_ratio=aspect_ratio, enhanced=False,
            params={"style_weight": style_weight, "enhance_prompt": enhance},
            generation_time_s=gen_time, output_filename=filename,
            output_size_bytes=len(out_bytes),
        )

        caption = f"**Style transfer: {prompt}**\nweight `{style_weight}` | `{aspect_ratio}` | `{gen_time}s`"
        discord_result = post_to_discord_webhook(out_bytes, filename, caption)

        result = {
            "status": "ok",
            "prompt_id": prompt_id,
            "filename": filename,
            "size_bytes": len(out_bytes),
            "style_weight": style_weight,
        }
        if discord_result:
            attachments = discord_result.get("attachments", [])
            if attachments:
                result["discord_url"] = attachments[0].get("url", "")
            result["discord_posted"] = True
        else:
            result["discord_posted"] = False

        return result


@app.post("/restyle")
async def restyle(
    style_image: UploadFile = File(...),
    input_image: UploadFile = File(...),
    prompt: str = Form("a photograph"),
    seed: int = Form(-1),
    style_weight: float = Form(0.85),
    strength: float = Form(0.65),
):
    """Restyle — apply a reference image's style/aesthetic to an existing photo.

    Great for: "make this group photo look like a Renaissance painting" or
    "turn this selfie into anime style" using a reference image.

    style_weight: How strongly to match the reference style (0.5-1.0).
    strength: How much to change the input (0.3=subtle, 0.8=heavy transformation).
    """
    if not 0.0 <= style_weight <= 1.5:
        raise HTTPException(400, "style_weight must be between 0.0 and 1.5")
    if not 0.0 < strength <= 1.0:
        raise HTTPException(400, "strength must be between 0.0 (exclusive) and 1.0")

    # Pre-flight
    try:
        r = httpx.get(f"{COMFYUI_URL}/object_info/IPAdapterAdvanced", timeout=10)
        if r.status_code != 200 or "IPAdapterAdvanced" not in r.json():
            return JSONResponse(status_code=503, content={"error": "IPAdapter nodes unavailable"})
    except Exception as e:
        return JSONResponse(status_code=503, content={"error": f"Cannot verify IPAdapter: {e}"})

    if generation_lock.locked():
        return JSONResponse(status_code=429, content={"error": "Generation in progress"})

    try:
        style_bytes = await style_image.read()
        input_bytes = await input_image.read()
    except Exception as e:
        raise HTTPException(400, f"Failed to read images: {e}")

    async with generation_lock:
        gen_start = time.time()
        log.info(f"restyle: weight={style_weight}, strength={strength}, prompt={prompt[:80]}...")

        try:
            style_filename = upload_image_to_comfyui(style_bytes, style_image.filename or "style_ref.png")
            input_filename = upload_image_to_comfyui(input_bytes, input_image.filename or "input.png")
        except Exception as e:
            raise HTTPException(502, f"Failed to upload images: {e}")

        try:
            workflow = build_restyle_workflow(
                style_filename, input_filename,
                prompt_text=prompt, seed=seed,
                style_weight=style_weight, strength=strength,
            )
            prompt_id, client_id = queue_prompt(workflow)
        except Exception as e:
            raise HTTPException(502, f"Failed to queue restyle: {e}")

        log.info(f"Queued restyle prompt_id={prompt_id[:8]}...")

        status, detail = await asyncio.to_thread(wait_for_completion, prompt_id, 300)
        if status == "timeout":
            raise HTTPException(504, "Restyle timed out after 300s")
        if status == "error":
            raise HTTPException(502, f"Restyle error: {detail}")

        images = get_output_images(prompt_id)
        if not images:
            raise HTTPException(500, "No output images returned")

        out_bytes = download_image_bytes(images[0])
        filename = images[0]["filename"]
        gen_time = round(time.time() - gen_start, 1)
        log.info(f"restyle done: {filename} ({len(out_bytes)} bytes, {gen_time}s)")

        log_generation(
            prompt_id=prompt_id, mode="restyle", model="juggernaut+ipadapter",
            prompt=prompt, seed=seed, aspect_ratio=None, enhanced=False,
            params={"style_weight": style_weight, "strength": strength},
            generation_time_s=gen_time, output_filename=filename,
            output_size_bytes=len(out_bytes),
        )

        caption = f"**Restyle: {prompt}**\nstyle_weight `{style_weight}` | strength `{strength}` | `{gen_time}s`"
        discord_result = post_to_discord_webhook(out_bytes, filename, caption)

        result = {
            "status": "ok",
            "prompt_id": prompt_id,
            "filename": filename,
            "size_bytes": len(out_bytes),
            "style_weight": style_weight,
            "strength": strength,
        }
        if discord_result:
            attachments = discord_result.get("attachments", [])
            if attachments:
                result["discord_url"] = attachments[0].get("url", "")
            result["discord_posted"] = True
        else:
            result["discord_posted"] = False

        return result


@app.get("/download/{prompt_id}")
async def download(prompt_id: str):
    """Download the output image for a completed prompt directly over LAN."""
    try:
        images = get_output_images(prompt_id)
        if not images:
            raise HTTPException(404, "No images found for this prompt_id")
        image_bytes = download_image_bytes(images[0])
        filename = images[0]["filename"]
        return Response(
            content=image_bytes,
            media_type="image/png",
            headers={"Content-Disposition": f'inline; filename="{filename}"'},
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Failed to download image: {e}")


# ── Experiment Tracking Endpoints ─────────────────────────────


class RateRequest(BaseModel):
    rating: int = Field(..., ge=1, le=5, description="Quality rating 1-5")
    notes: str = Field("", description="Optional notes about what makes this good/bad")


@app.post("/experiments/rate/{prompt_id}")
async def rate_generation(prompt_id: str, req: RateRequest):
    """Rate a generation 1-5 for quality tracking."""
    conn = sqlite3.connect(str(EXPERIMENTS_DB))
    cur = conn.execute("UPDATE generations SET rating=?, rating_notes=? WHERE prompt_id=?",
                       (req.rating, req.notes, prompt_id))
    conn.commit()
    if cur.rowcount == 0:
        conn.close()
        raise HTTPException(404, f"No generation found with prompt_id '{prompt_id}'")
    conn.close()
    return {"status": "ok", "prompt_id": prompt_id, "rating": req.rating}


@app.get("/experiments")
async def list_experiments(
    mode: str | None = None,
    model: str | None = None,
    enhanced: bool | None = None,
    rated_only: bool = False,
    min_rating: int | None = None,
    sort_by: str = "created_at",
    order: str = "desc",
    limit: int = 50,
    offset: int = 0,
):
    """Query generation experiments with filtering and sorting.

    sort_by: created_at, generation_time_s, output_size_bytes, rating
    order: asc, desc
    """
    allowed_sorts = {"created_at", "generation_time_s", "output_size_bytes", "rating", "seed", "model", "mode"}
    if sort_by not in allowed_sorts:
        raise HTTPException(400, f"sort_by must be one of: {allowed_sorts}")
    if order not in ("asc", "desc"):
        raise HTTPException(400, "order must be 'asc' or 'desc'")

    conditions = []
    params = []

    if mode:
        conditions.append("mode = ?")
        params.append(mode)
    if model:
        conditions.append("model = ?")
        params.append(model)
    if enhanced is not None:
        conditions.append("enhanced = ?")
        params.append(int(enhanced))
    if rated_only:
        conditions.append("rating IS NOT NULL")
    if min_rating is not None:
        conditions.append("rating >= ?")
        params.append(min_rating)

    where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    query = f"""
        SELECT id, prompt_id, created_at, mode, model, prompt, seed,
               aspect_ratio, enhanced, params, generation_time_s,
               output_filename, output_size_bytes, output_width, output_height,
               rating, rating_notes, status
        FROM generations
        {where}
        ORDER BY {sort_by} {order}
        LIMIT ? OFFSET ?
    """
    params.extend([limit, offset])

    conn = sqlite3.connect(str(EXPERIMENTS_DB))
    conn.row_factory = sqlite3.Row
    rows = conn.execute(query, params).fetchall()

    # Also get total count
    count_query = f"SELECT COUNT(*) FROM generations {where}"
    total = conn.execute(count_query, params[:-2] if params[:-2] else []).fetchone()[0]
    conn.close()

    experiments = []
    for row in rows:
        exp = dict(row)
        exp["params"] = json.loads(exp["params"]) if exp["params"] else {}
        exp["enhanced"] = bool(exp["enhanced"])
        experiments.append(exp)

    return {"total": total, "experiments": experiments}


@app.get("/experiments/stats")
async def experiment_stats():
    """Aggregate statistics across all generations — find optimal settings."""
    conn = sqlite3.connect(str(EXPERIMENTS_DB))
    conn.row_factory = sqlite3.Row

    # Overall stats
    overall = conn.execute("""
        SELECT COUNT(*) as total,
               COUNT(rating) as rated,
               ROUND(AVG(rating), 2) as avg_rating,
               ROUND(AVG(generation_time_s), 1) as avg_time_s,
               ROUND(AVG(output_size_bytes), 0) as avg_size_bytes
        FROM generations WHERE status = 'completed'
    """).fetchone()

    # Stats by mode
    by_mode = conn.execute("""
        SELECT mode, COUNT(*) as count,
               ROUND(AVG(rating), 2) as avg_rating,
               ROUND(AVG(generation_time_s), 1) as avg_time_s,
               COUNT(rating) as rated
        FROM generations WHERE status = 'completed'
        GROUP BY mode ORDER BY count DESC
    """).fetchall()

    # Stats by model
    by_model = conn.execute("""
        SELECT model, COUNT(*) as count,
               ROUND(AVG(rating), 2) as avg_rating,
               ROUND(AVG(generation_time_s), 1) as avg_time_s,
               COUNT(rating) as rated
        FROM generations WHERE status = 'completed'
        GROUP BY model ORDER BY count DESC
    """).fetchall()

    # Enhanced vs standard comparison
    enhanced_cmp = conn.execute("""
        SELECT enhanced, COUNT(*) as count,
               ROUND(AVG(rating), 2) as avg_rating,
               ROUND(AVG(generation_time_s), 1) as avg_time_s,
               ROUND(AVG(output_size_bytes), 0) as avg_size_bytes
        FROM generations WHERE status = 'completed'
        GROUP BY enhanced
    """).fetchall()

    # Top rated (if any ratings exist)
    top_rated = conn.execute("""
        SELECT prompt_id, mode, model, prompt, seed, enhanced, rating, rating_notes,
               generation_time_s, output_filename
        FROM generations
        WHERE rating IS NOT NULL
        ORDER BY rating DESC, generation_time_s ASC
        LIMIT 10
    """).fetchall()

    conn.close()

    return {
        "overall": dict(overall),
        "by_mode": [dict(r) for r in by_mode],
        "by_model": [dict(r) for r in by_model],
        "enhanced_vs_standard": [dict(r) for r in enhanced_cmp],
        "top_rated": [dict(r) for r in top_rated],
    }


@app.get("/experiments/compare")
async def compare_experiments(prompt_ids: str):
    """Compare specific generations side by side. Pass comma-separated prompt_ids."""
    ids = [pid.strip() for pid in prompt_ids.split(",") if pid.strip()]
    if not ids:
        raise HTTPException(400, "Provide comma-separated prompt_ids")

    placeholders = ",".join("?" * len(ids))
    conn = sqlite3.connect(str(EXPERIMENTS_DB))
    conn.row_factory = sqlite3.Row
    rows = conn.execute(f"""
        SELECT * FROM generations WHERE prompt_id IN ({placeholders})
    """, ids).fetchall()
    conn.close()

    results = []
    for row in rows:
        exp = dict(row)
        exp["params"] = json.loads(exp["params"]) if exp["params"] else {}
        exp["enhanced"] = bool(exp["enhanced"])
        results.append(exp)

    return {"count": len(results), "experiments": results}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("BRIDGE_PORT", "8100"))
    uvicorn.run(app, host="0.0.0.0", port=port)
