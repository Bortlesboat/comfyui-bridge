# ComfyUI Bridge — Workflow Reference

Central documentation for all ComfyUI workflows used by the bridge server.

## Workflow Inventory

| # | File | Type | Model | Speed | Enhanced Variant |
|---|------|------|-------|-------|-----------------|
| 1 | `juggernaut_txt2img.json` | txt2img | Juggernaut XL Ragnarok | ~5 min | Yes |
| 2 | `juggernaut_img2img.json` | img2img | Juggernaut XL Ragnarok | ~5 min | No |
| 3 | `flux_txt2img.json` | txt2img | FLUX.1 Dev Q5 GGUF | ~10 min | No |
| 4 | `realvis_lightning.json` | txt2img | RealVisXL V5.0 Lightning | ~5 sec | Yes |
| 5 | `faceswap.json` | faceswap | ReActor inswapper_128 | ~15-45s | Yes |
| 6 | `faceswap_targeted.json` | faceswap | ReActor inswapper_128 | ~15-45s | No |
| 7 | `liveportrait_expression.json` | expression | LivePortrait | ~7s | No |
| 8 | `ipadapter_style.json` | style transfer | Juggernaut + IP-Adapter Plus | ~5 min | No |
| 9 | `ipadapter_restyle.json` | restyle | Juggernaut + IP-Adapter Plus | ~5 min | No |
| 10 | `juggernaut_txt2img_enhanced.json` | txt2img+enhanced | Juggernaut XL + FaceDetailer + 4x-UltraSharp | ~5.5 min | — |
| 11 | `realvis_lightning_enhanced.json` | txt2img+enhanced | RealVis Lightning + FaceDetailer + 4x-UltraSharp | ~10-15s | — |
| 12 | `faceswap_enhanced.json` | faceswap+enhanced | ReActor + 4x-UltraSharp | ~25-55s | — |

---

## Standard Workflows

### 1. `juggernaut_txt2img.json` — Juggernaut XL txt2img

**Node chain:** CheckpointLoader → CLIPTextEncode (pos/neg) → EmptyLatentImage → KSampler → VAEDecode → SaveImage

**Hardcoded params:**
- Model: `juggernautXL_ragnarok.safetensors`
- Sampler: `dpmpp_2m`, scheduler: `karras`, steps: 30, CFG: 3.0
- Default resolution: 832x1216 (portrait)

**Configurable via bridge:**
- Prompt text (node 6)
- Negative prompt (node 7)
- Width/height (node 5) — via aspect ratio
- Seed (node 3)

**Best for:** Architecture, luxury interiors, landscapes, vehicles, textures.

---

### 2. `juggernaut_img2img.json` — Juggernaut XL img2img

**Node chain:** LoadImage → ImageScale(1024x1024) → VAEEncode → KSampler → VAEDecode → SaveImage

**Configurable:** Input image (node 50), scale dimensions (node 51), prompt, negative, seed, denoise strength.

---

### 3. `flux_txt2img.json` — FLUX.1 Dev GGUF

**Node chain:** UnetLoaderGGUF + DualCLIPLoader → CLIPTextEncode → EmptySD3LatentImage → KSampler → VAEDecode → SaveImage

**Hardcoded params:**
- Model: `flux1-dev-Q5_K_S.gguf` (quantized)
- CLIP: `clip_l.safetensors` + `t5xxl_fp16.safetensors`
- VAE: `ae.safetensors`
- Sampler: `euler`, scheduler: `simple`, steps: 20, CFG: 1.0

**Note:** FLUX ignores negative prompts. No enhanced variant (FLUX workflows are already long).

---

### 4. `realvis_lightning.json` — RealVisXL V5.0 Lightning

**Node chain:** Same as juggernaut_txt2img but with Lightning model.

**Hardcoded params:**
- Model: `realvisxlV50_v50LightningBakedvae.safetensors`
- Sampler: `dpmpp_sde`, scheduler: `karras`, steps: 6, CFG: 1.5

**Best for:** People, portraits, lifestyle. Fastest model (~5 seconds).

---

### 5. `faceswap.json` — ReActor Face Swap

**Node chain:** LoadImage(source) + LoadImage(target) → ReActorFaceBoost → ReActorFaceSwap → SaveImage

**Hardcoded params:**
- Swap model: `inswapper_128.onnx`
- Face detector: `retinaface_resnet50`
- Face restore: `codeformer-v0.1.0.pth`

**Configurable:** Source/target images, face_restore_visibility (0-1), codeformer_weight (0-1), face_boost on/off.

---

### 6. `faceswap_targeted.json` — Targeted Face Swap

Identical to `faceswap.json` but with configurable `input_faces_index` and `source_faces_index` for multi-face images.

---

### 7. `liveportrait_expression.json` — LivePortrait Expression Editor

**Node chain:** LoadImage → ExpressionEditor → SaveImage

**Configurable:** All expression params (smile, blink, eyebrow, wink, pupil_x/y, aaa, eee, woo, rotate_pitch/yaw/roll, crop_factor).

**Note:** Models auto-download (~635MB) on first run. ~21s first run, ~7s after.

---

### 8. `ipadapter_style.json` — IP-Adapter Style Transfer

**Node chain:** CheckpointLoader + CLIPVisionLoader + IPAdapterModelLoader → LoadImage(style ref) → IPAdapterAdvanced → KSampler → VAEDecode → SaveImage

**Hardcoded params:**
- Model: `juggernautXL_ragnarok.safetensors`
- IP-Adapter: `ip-adapter-plus_sdxl_vit-h.safetensors`
- CLIP Vision: `clip_vision_h.safetensors`
- Sampler: `dpmpp_2m`, karras, 30 steps, CFG 3.0

**Configurable:** Style reference image, prompt, latent dimensions, seed, IP-Adapter weight (0-1.5).

---

### 9. `ipadapter_restyle.json` — IP-Adapter Restyle

**Node chain:** Same as style transfer but with img2img: input image → ImageScale → VAEEncode → latent, then IPAdapter conditioning + KSampler with denoise < 1.0.

**Configurable:** Style ref, input image, prompt, seed, style weight, denoise strength.

---

## Enhanced Workflows

Enhanced variants add post-processing quality improvements using installed-but-dormant nodes. They don't modify the originals — separate JSON files.

### 10. `juggernaut_txt2img_enhanced.json`

**Chain extension:** ...VAEDecode → **FaceDetailer** → **4x-UltraSharp** → **ImageScaleBy(0.5)** → SaveImage

**FaceDetailer settings:**
- `guide_size`: 768 (face crop size for re-generation)
- `denoise`: 0.20 (subtle refinement, not full regeneration)
- `cfg`: 3.0, `steps`: 20 (matching Juggernaut settings)
- `bbox_detector`: face_yolov8m.pt (YOLO face detection)
- `sam_model`: sam_vit_b (SAM segmentation for precise masking)

**Upscale chain:** 4x-UltraSharp pixel upscale → 0.5x bicubic downscale = net 2x resolution.

**Safe for landscapes:** FaceDetailer is a no-op when no faces detected.
**Adds:** ~30 seconds. Output prefix: `AV_Juggernaut_Enhanced_`.

---

### 11. `realvis_lightning_enhanced.json`

Same enhancement chain but FaceDetailer uses RealVis-compatible settings:
- `cfg`: 1.5, `steps`: 4, `sampler`: dpmpp_sde (matching Lightning)

**Adds:** ~5-10 seconds to a 5-second workflow. Output prefix: `AV_RealVis_Enhanced_`.

---

### 12. `faceswap_enhanced.json`

**Chain extension:** ...ReActorFaceSwap → **4x-UltraSharp** → **ImageScaleBy(0.5)** → SaveImage

No FaceDetailer needed — CodeFormer already handles face restoration in the ReActor node.

**Adds:** ~10 seconds. Output prefix: `AV_Faceswap_Enhanced_`.

---

## Installed but Unused Nodes

These are installed via custom node packs but not used in any current workflow:

| Node | Pack | Potential Use |
|------|------|--------------|
| FaceDetailer | Impact Pack | **Now used in enhanced workflows** |
| UltralyticsDetectorProvider | Impact Pack | **Now used in enhanced workflows** |
| SAMLoader | Impact Pack | **Now used in enhanced workflows** |
| ImageUpscaleWithModel | Core | **Now used in enhanced workflows** |
| UpscaleModelLoader | Core | **Now used in enhanced workflows** |
| ImageScaleBy | Core | **Now used in enhanced workflows** |

### Downloaded Models (for enhanced workflows)

| Model | Path | Purpose |
|-------|------|---------|
| `face_yolov8m.pt` | `models/ultralytics/bbox/` | YOLO face bounding box detection |
| `sam_vit_b_01ec64.pth` | `models/sams/` | SAM segmentation for precise face masking |
| `4x-UltraSharp.pth` | `models/upscale_models/` | Pixel-space 4x upscaler |

---

## A/B Testing

Compare standard vs enhanced output with deterministic seeds:

```bash
# Standard
uv run comfyui_generate.py --prompt "a portrait" --seed 42 --filename standard.png

# Enhanced (same seed)
uv run comfyui_generate.py --prompt "a portrait" --seed 42 --enhanced --filename enhanced.png
```

Enhanced outputs use `AV_*_Enhanced_` filename prefix in ComfyUI's output folder for easy visual comparison. Discord captions show `[ENHANCED]` tag.

---

## Experiment Tracking

All generations are automatically logged to `experiments.db` (SQLite) with timing, model, prompt, seed, and enhanced flag.

**Endpoints:**
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/experiments` | GET | List recent generations (filterable by `?model=`, `?enhanced=true`) |
| `/experiments/stats` | GET | Aggregate stats: avg time, count, avg rating by model/enhanced |
| `/experiments/rate/{prompt_id}` | POST | Rate a generation 1-5 (`{"rating": 4}`) |
| `/experiments/compare` | GET | Side-by-side standard vs enhanced comparison stats |
| `/diagnostics` | GET | GPU, VRAM, queue status, workflow inventory, experiment stats |
| `/faceswap/pipeline` | POST | Faceswap + Juggernaut img2img cleanup in one call (swap + cleanup) |

**A/B workflow:** Generate same prompt+seed with and without `--enhanced`, then rate both via `/experiments/rate/{prompt_id}`. Use `/experiments/compare` to see aggregate quality differences.

---

## VRAM Safety

- FaceDetailer operates on small face patches (384px guide_size), not full image
- 4x-UltraSharp is pixel-space (not latent), memory-efficient
- Estimated peak: +1-2GB over base workflow
- If OOM: reduce `guide_size` to 256 in enhanced JSON or skip SAM

---

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| Style-transfer/restyle returns 503 | ~~`IPAdapterApply` wrong node name~~ Fixed → `IPAdapterAdvanced` | Already fixed in v1.1 |
| `capabilities.ipadapter: false` | IPAdapter node name mismatch | Verify `IPAdapterAdvanced` in `/object_info` |
| Enhanced workflow fails with node error | Missing Impact Pack or upscale model | Install Impact Pack, download 4x-UltraSharp.pth |
| OOM on enhanced workflow | VRAM exhausted by upscale + FaceDetailer | Reduce guide_size to 256, or use standard workflow |
| FaceDetailer has no effect | No faces detected in image (expected for landscapes) | Not a bug — FaceDetailer is a no-op without faces |
| LivePortrait first run slow (~21s) | Models downloading (~635MB) | Normal, subsequent runs ~7s |
