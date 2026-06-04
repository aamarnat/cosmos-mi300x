# Cosmos Repository Analysis: Diffusion 14B Video2World Pipeline

**Repository location:** `/home/aamarnat/cosmos_workspace/Cosmos`  
**Analysed for:** Cosmos 1.0 Diffusion 14B Video-to-World (Predict) inference  
**Date analysed:** 2026-06-04

---

## 1. Repository Layout

```
cosmos_workspace/Cosmos/
├── cosmos1/
│   ├── models/
│   │   ├── common/
│   │   │   ├── base_world_generation_pipeline.py   ← abstract base pipeline
│   │   │   └── t5_text_encoder.py
│   │   ├── diffusion/
│   │   │   ├── config/
│   │   │   │   ├── config.py                        ← make_config() entry-point
│   │   │   │   ├── registry.py                      ← registers net/tokenizer/conditioner configs
│   │   │   │   ├── base/
│   │   │   │   │   ├── model.py                     ← DefaultModelConfig (precision="bfloat16")
│   │   │   │   │   ├── net.py                       ← FADITV2Config, FADITV2_14B_Config
│   │   │   │   │   ├── conditioner.py
│   │   │   │   │   └── tokenizer.py                 ← get_cosmos_diffusion_tokenizer_comp8x8x8()
│   │   │   │   └── inference/
│   │   │   │       ├── cosmos-1-diffusion-video2world.py  ← experiment config (not used directly)
│   │   │   │       └── cosmos-1-diffusion-text2world.py
│   │   │   ├── inference/
│   │   │   │   ├── world_generation_pipeline.py     ← DiffusionText2WorldGenerationPipeline
│   │   │   │   │                                       DiffusionVideo2WorldGenerationPipeline  ← USE THIS
│   │   │   │   ├── inference_utils.py               ← helper functions
│   │   │   │   ├── video2world.py                   ← CLI entry-point / usage example
│   │   │   │   └── text2world.py
│   │   │   ├── model/
│   │   │   │   ├── model_t2w.py                     ← DiffusionT2WModel (base, has encode/decode)
│   │   │   │   └── model_v2w.py                     ← DiffusionV2WModel (inherits T2W)
│   │   │   ├── module/
│   │   │   │   └── pretrained_vae.py                ← JITVAE, VideoJITTokenizer, JointImageVideoSharedJITTokenizer
│   │   │   └── networks/
│   │   │       ├── general_dit.py
│   │   │       └── general_dit_video_conditioned.py ← VideoExtendGeneralDIT
│   │   ├── guardrail/
│   │   └── tokenizer/
│   └── scripts/
└── checkpoints/                                      ← weights live here (see §4)
```

---

## 2. Correct Pipeline Class for 14B Predict (Video2World)

**"Cosmos 2.5 Predict 14B"** maps to **`Cosmos-1.0-Diffusion-14B-Video2World`** in this
codebase. The `Video2World` task corresponds to "predict" — given an input image or short video,
predict/generate the future frames.

### Import Statement

```python
from cosmos1.models.diffusion.inference.world_generation_pipeline import (
    DiffusionVideo2WorldGenerationPipeline,
)
```

**Class hierarchy:**
```
BaseWorldGenerationPipeline          (cosmos1/models/common/base_world_generation_pipeline.py)
  └── DiffusionText2WorldGenerationPipeline   (cosmos1/models/diffusion/inference/world_generation_pipeline.py)
        └── DiffusionVideo2WorldGenerationPipeline   ← THE CORRECT CLASS
```

### Supporting Imports

```python
# If constructing the underlying model objects directly:
from cosmos1.models.diffusion.model.model_v2w import DiffusionV2WModel
from cosmos1.models.diffusion.model.model_t2w import DiffusionT2WModel

# Utility helpers (optional, used internally by the pipeline):
from cosmos1.models.diffusion.inference.inference_utils import (
    load_model_by_config,
    load_network_model,
    load_tokenizer_model,
    get_video_batch,
    get_condition_latent,
    generate_world_from_video,
    read_video_or_image_into_frames_BCTHW,
    compute_num_latent_frames,
)

# Config system (used internally):
from cosmos1.utils.config_helper import get_config_module, override
```

---

## 3. Pipeline Constructor Signature

```python
pipeline = DiffusionVideo2WorldGenerationPipeline(
    # --- Required ---
    inference_type="video2world",               # str; must be "video2world"
    checkpoint_dir="checkpoints",               # str; root dir that holds all model subdirs
    checkpoint_name="Cosmos-1.0-Diffusion-14B-Video2World",  # str; subdir name

    # --- Optional: prompt upsampler (VLM) ---
    prompt_upsampler_dir="Pixtral-12B",         # str | None; relative to checkpoint_dir
    enable_prompt_upsampler=True,               # bool; True = use VLM to derive prompt from image

    # --- Optional: text input flag ---
    has_text_input=True,                        # bool; enables text guardrail

    # --- Optional: GPU memory offloading flags ---
    offload_network=False,                      # bool; reload DiT from disk each call
    offload_tokenizer=False,                    # bool; reload VAE tokenizer each call
    offload_text_encoder_model=False,           # bool; reload T5 each call
    offload_prompt_upsampler=False,             # bool; reload VLM each call
    offload_guardrail_models=False,             # bool; reload guardrail models each call

    # --- Optional: generation hyperparameters ---
    guidance=7.0,                               # float; classifier-free guidance scale
    num_steps=35,                               # int; diffusion sampling steps
    height=704,                                 # int; output frame height (pixels)
    width=1280,                                 # int; output frame width (pixels)
    fps=24,                                     # int; output video fps
    num_video_frames=121,                       # int; total frames to generate (only 121 supported)
    seed=0,                                     # int; random seed

    # --- Video2World specific ---
    num_input_frames=1,                         # int; conditioning frames (1 or 9)
)
```

**Key internal actions during `__init__`:**
1. Sets `self.model_name = "Cosmos_1_0_Diffusion_Video2World_14B"` (mapped via `MODEL_NAME_DICT`).
2. Calls `super().__init__()` → `BaseWorldGenerationPipeline.__init__()` which:
   - Calls `self._load_model()` → builds `DiffusionV2WModel` from hydra/lazy config.
   - Loads T5 text encoder (`CosmosT5TextEncoder`).
   - Loads text + video guardrail models.
   - Calls `self._load_network()` → loads `checkpoints/Cosmos-1.0-Diffusion-14B-Video2World/model.pt`.
   - Calls `self._load_tokenizer()` → loads `checkpoints/Cosmos-1.0-Tokenizer-CV8x8x8/`.
3. Optionally loads VLM prompt upsampler from `checkpoints/Pixtral-12B/`.

**Model name → config name mapping** (defined in `video2world.py`):
```python
MODEL_NAME_DICT = {
    "Cosmos-1.0-Diffusion-7B-Text2World":  "Cosmos_1_0_Diffusion_Text2World_7B",
    "Cosmos-1.0-Diffusion-14B-Text2World": "Cosmos_1_0_Diffusion_Text2World_14B",
    "Cosmos-1.0-Diffusion-7B-Video2World": "Cosmos_1_0_Diffusion_Video2World_7B",
    "Cosmos-1.0-Diffusion-14B-Video2World":"Cosmos_1_0_Diffusion_Video2World_14B",  # ← used for 14B
}
```

---

## 4. Checkpoint / Config File Structure

No external YAML/JSON config files need to be provided at runtime — the config is fully
Pythonic (hydra / lazy-config), registered in `registry.py` and resolved by `make_config()`.

**Required checkpoint directory layout** (under `checkpoint_dir`):

```
checkpoints/
├── Cosmos-1.0-Diffusion-14B-Video2World/
│   └── model.pt                          ← DiT weights (loaded by _load_network)
├── Cosmos-1.0-Tokenizer-CV8x8x8/
│   ├── encoder.jit                       ← JIT-scripted VAE encoder
│   ├── decoder.jit                       ← JIT-scripted VAE decoder
│   └── mean_std.pt                       ← per-channel latent mean & std
├── Pixtral-12B/                          ← (only if enable_prompt_upsampler=True)
│   └── ...
└── Cosmos-1.0-Guardrail/
    ├── aegis/
    ├── blocklist/
    ├── face_blur_filter/
    └── video_content_safety_filter/
```

**Python config entry-point** (used internally, no manual loading required):
```python
# cosmos1/models/diffusion/config/config.py
from cosmos1.utils.config_helper import get_config_module, override
config_module = get_config_module("cosmos1/models/diffusion/config/config.py")
config = importlib.import_module(config_module).make_config()
config = override(config, ["--", "experiment=Cosmos_1_0_Diffusion_Video2World_14B"])
```

---

## 5. Inference Method Signature

### High-level (recommended): `pipeline.generate()`

```python
result = pipeline.generate(
    prompt="A camera slowly pans right revealing a futuristic city",  # str; text prompt
                                                                       #   (ignored if enable_prompt_upsampler=True)
    image_or_video_path="/path/to/input.mp4",  # str; path to conditioning image (.jpg/.png) or video (.mp4)
    negative_prompt="ugly, blurry, static ...",  # str | None; optional negative prompt
)

# Returns:
#   tuple[np.ndarray, str]  — (video_frames, final_prompt_used)
#   None                    — if content blocked by guardrail
video_frames, used_prompt = result
# video_frames: np.ndarray, dtype=uint8, shape=[T, H, W, 3], values in [0, 255]
# used_prompt:  str (may be VLM-upsampled from the input image)
```

**Full pipeline steps inside `generate()`:**
1. Guardrail check on text prompt (or skip if using prompt upsampler).
2. VLM prompt upsampler: analyzes `image_or_video_path` to generate a rich text description.
3. Guardrail check on upsampled prompt.
4. T5 text encoder → prompt embedding `[1, 512, 4096]` @ bfloat16.
5. VAE encode input frames → condition latent `[1, 16, T_lat, H_lat, W_lat]`.
6. Diffusion denoising (35 steps by default) with classifier-free guidance (scale=7.0).
7. VAE decode latent → pixel video tensor.
8. Video guardrail + face-blur filter.
9. Return `(video_array, prompt_string)`.

### Low-level helper functions (for custom integration)

```python
# Encode conditioning image/video to latent space:
from cosmos1.models.diffusion.inference.inference_utils import get_condition_latent

condition_latent = get_condition_latent(
    model=pipeline.model,               # DiffusionV2WModel instance
    input_image_or_video_path="/path/to/input.mp4",
    num_input_frames=1,                 # int: 1 (single frame) or 9 (multi-frame)
    state_shape=pipeline.model.state_shape,  # [16, 16, 88, 160]
)
# Returns: torch.Tensor, shape [1, 16, T_lat, H_lat, W_lat], dtype=bfloat16, on CUDA

# Read raw video/image into tensor (for custom preprocessing):
from cosmos1.models.diffusion.inference.inference_utils import read_video_or_image_into_frames_BCTHW

frames = read_video_or_image_into_frames_BCTHW(
    input_path="/path/to/input.mp4",
    input_path_format="mp4",            # str: "mp4", "jpg", "png", etc.
    H=704,                              # int | None: target height
    W=1280,                             # int | None: target width
    normalize=True,                     # bool: normalizes to [-1, 1] as bfloat16
    max_frames=-1,                      # int: -1 = all frames
)
# Returns: torch.Tensor, shape [1, 3, T, H, W], dtype=bfloat16, on CUDA, values in [-1, 1]

# Run the diffusion denoising directly:
from cosmos1.models.diffusion.inference.inference_utils import (
    get_video_batch, generate_world_from_video
)

data_batch, state_shape = get_video_batch(
    model=pipeline.model,
    prompt_embedding=prompt_embedding,              # [1, 512, 4096] bfloat16 CUDA
    negative_prompt_embedding=neg_prompt_embedding, # [1, 512, 4096] | None
    height=704, width=1280, fps=24, num_video_frames=121,
)

sample = generate_world_from_video(
    model=pipeline.model,
    state_shape=pipeline.model.state_shape,  # [16, 16, 88, 160]
    is_negative_prompt=True,
    data_batch=data_batch,
    guidance=7.0,
    num_steps=35,
    seed=0,
    condition_latent=condition_latent,   # [1, 16, T_lat, H_lat, W_lat]
    num_input_frames=1,
)
# Returns: torch.Tensor latent, shape [1, 16, 16, 88, 160], bfloat16
```

---

## 6. VAE (Tokenizer) — Integrated, NOT Separate

The VAE decoder is **fully integrated** into the pipeline — it is NOT a separately called step.
Internally, `_run_tokenizer_decoding()` calls `model.decode(sample)`:

```python
# Inside DiffusionText2WorldGenerationPipeline._run_tokenizer_decoding():
def _run_tokenizer_decoding(self, sample: torch.Tensor) -> np.ndarray:
    # sample shape: [1, 16, T_lat, H_lat, W_lat], bfloat16
    video = (1.0 + self.model.decode(sample)).clamp(0, 2) / 2   # → [1, 3, T, H, W], bfloat16
    video = (video[0].permute(1, 2, 3, 0) * 255).to(torch.uint8).cpu().numpy()
    # → np.ndarray, shape [T, H, W, 3], uint8, values [0, 255]
    return video
```

`model.decode()` call chain:
```python
# DiffusionT2WModel.decode():
def decode(self, latent: torch.Tensor) -> torch.Tensor:
    return self.tokenizer.decode(latent / self.sigma_data)  # sigma_data = 0.5 → divides by 0.5
```

`self.tokenizer` is a `JointImageVideoSharedJITTokenizer` which wraps a `VideoJITTokenizer`:
- For multi-frame input (T > 1): uses `video_vae.decode()` — a JIT-scripted convolutional VAE.
- For single-frame input (T == 1): uses `image_vae.decode()`.

**VAE compression factors:**
- Spatial: **8×** (704px → 88 latent rows, 1280px → 160 latent cols)
- Temporal: **8×** with chunking (`pixel_chunk_duration=121` → `latent_chunk_duration=16`)

**If you want to call VAE decode manually:**
```python
# model.tokenizer is a JointImageVideoSharedJITTokenizer
raw_pixel = model.tokenizer.decode(latent / model.sigma_data)
# latent: [1, 16, 16, 88, 160] bfloat16
# raw_pixel: [1, 3, 121, 704, 1280] bfloat16, values roughly in [-1, 1]
```

---

## 7. Expected Input / Output Tensor Shapes

### Input: Conditioning Image or Video

| Format | Accepted extensions | Notes |
|--------|-------------------|-------|
| Image  | `.jpg`, `.jpeg`, `.png` | Single frame; RGBA→RGB composited on white |
| Video  | `.mp4` (via ffmpeg/imageio) | Must have ≥ `num_input_frames` frames |

**After `read_video_or_image_into_frames_BCTHW()` (internal preprocessing):**
```
Shape:  [1, 3, T_in, H, W]
dtype:  torch.bfloat16
device: CUDA
range:  [-1.0, 1.0]   (formula: pixel / 128.0 - 1.0)
resize: bicubic antialias to (704, 1280) by default
```

**Condition latent (after VAE encode):**
```
Shape:  [1, 16, T_lat_cond, 88, 160]
dtype:  torch.bfloat16
device: CUDA
where:  T_lat_cond depends on num_input_frames and VAE chunking
        num_input_frames=1 → T_lat_cond=1
        num_input_frames=9 → T_lat_cond=2
```

### Input: Text Prompt Embedding

```
Shape:  [1, 512, 4096]
dtype:  torch.bfloat16
device: CUDA
```
Produced by `CosmosT5TextEncoder.encode_prompts()`.

### Data Batch Dictionary (input to diffusion model)

| Key | Shape | dtype |
|-----|-------|-------|
| `"video"` | `[1, 3, 121, 704, 1280]` | uint8 (zeros placeholder) |
| `"t5_text_embeddings"` | `[1, 512, 4096]` | bfloat16 |
| `"t5_text_mask"` | `[1, 512]` | bfloat16 |
| `"image_size"` | `[1, 4]` | bfloat16 |
| `"fps"` | `[1]` | bfloat16 |
| `"num_frames"` | `[1]` | bfloat16 |
| `"padding_mask"` | `[1, 1, 704, 1280]` | bfloat16 |
| `"neg_t5_text_embeddings"` | `[1, 512, 4096]` | bfloat16 (if negative prompt) |
| `"neg_t5_text_mask"` | `[1, 512]` | bfloat16 (if negative prompt) |

### Diffusion Latent State Shape

```
[C=16, T_lat=16, H_lat=88, W_lat=160]   (for 704×1280, 121 frames)
```

Computed as:
```python
state_shape = [
    model.tokenizer.channel,                              # 16
    model.tokenizer.get_latent_num_frames(121),           # 16  (121 → 16 via 8× temporal compression)
    704 // model.tokenizer.spatial_compression_factor,    # 88  (704 / 8)
    1280 // model.tokenizer.spatial_compression_factor,   # 160 (1280 / 8)
]
```

### Diffusion Sampler Output (latent)

```
Shape:  [1, 16, 16, 88, 160]
dtype:  bfloat16
device: CUDA
```

### VAE Decode Output (before normalization)

```
Shape:  [1, 3, 121, 704, 1280]
dtype:  bfloat16
range:  approximately [-1, 1]
```

### Final Output from `pipeline.generate()`

```
Type:   np.ndarray
Shape:  [121, 704, 1280, 3]     (T, H, W, C) — RGB
dtype:  uint8
range:  [0, 255]
```

---

## 8. Precision / dtype Summary

| Component | Precision | Notes |
|-----------|-----------|-------|
| DiT network | **bfloat16** | Set by `DefaultModelConfig.precision = "bfloat16"` |
| Tokenizer (VAE) | **bfloat16** | `VideoJITTokenizer(is_bf16=True)` |
| T5 text encoder | bfloat16 | Cast on encode |
| Condition latent | bfloat16 | Explicitly cast: `.to(torch.bfloat16)` |
| Diffusion noise | float32 → bfloat16 | Random init in float32, sampling in bfloat16 |
| Output video | uint8 | After decode + clamp + ×255 |

---

## 9. Architecture Config for 14B (for reference)

Defined in `cosmos1/models/diffusion/config/base/net.py` + `registry.py`:

```python
# FADiT-V2 14B network
FADITV2_14B_Config:
    model_channels = 5120      # (7B: 4096)
    num_heads      = 40        # (7B: 32)
    num_blocks     = 36        # (7B: 28)
    in_channels    = 16        # latent channels
    out_channels   = 16
    patch_spatial  = 2
    patch_temporal = 1
    block_config   = "FA-CA-MLP"
    max_img_h      = 240
    max_img_w      = 240
    max_frames     = 128

# 14B Video2World additions (VideoExtendGeneralDIT):
    extra_per_block_abs_pos_emb = True
    rope_h_extrapolation_ratio  = 2.0
    rope_w_extrapolation_ratio  = 2.0
    rope_t_extrapolation_ratio  = 2.0
    extra_h_extrapolation_ratio = 2.0
    extra_w_extrapolation_ratio = 2.0
    extra_t_extrapolation_ratio = 2.0
    extra_per_block_abs_pos_emb_type = "learnable"
```

**Latent shape config:**
```python
latent_shape = [16, 16, 88, 160]   # [C, T_lat, H_lat, W_lat]
```

---

## 10. Minimal End-to-End Usage Example

```python
import torch
from cosmos1.models.diffusion.inference.world_generation_pipeline import (
    DiffusionVideo2WorldGenerationPipeline,
)

torch.enable_grad(False)

pipeline = DiffusionVideo2WorldGenerationPipeline(
    inference_type="video2world",
    checkpoint_dir="checkpoints",
    checkpoint_name="Cosmos-1.0-Diffusion-14B-Video2World",
    prompt_upsampler_dir="Pixtral-12B",
    enable_prompt_upsampler=True,     # VLM generates prompt from input image
    guidance=7.0,
    num_steps=35,
    height=704,
    width=1280,
    fps=24,
    num_video_frames=121,
    num_input_frames=1,               # 1 = single-frame conditioning
    seed=42,
)

result = pipeline.generate(
    prompt=None,                               # ignored when enable_prompt_upsampler=True
    image_or_video_path="/path/to/frame.jpg",  # or .mp4 for video conditioning
    negative_prompt=(
        "The video captures a series of frames showing ugly scenes, "
        "static with no motion, motion blur, over-saturation ..."
    ),
)

if result is None:
    print("Guardrail blocked generation")
else:
    video_np, used_prompt = result
    # video_np: np.ndarray [121, 704, 1280, 3] uint8
    print(f"Generated video shape: {video_np.shape}")
    print(f"Prompt used: {used_prompt}")

    # Save video
    from cosmos1.utils.io import save_video
    save_video(video=video_np, fps=24, H=704, W=1280,
               video_save_quality=5, video_save_path="output.mp4")
```

---

## 11. Notes on "Cosmos 2.5 Predict 14B"

The repository is versioned as **Cosmos 1.0** — there is **no "Cosmos 2.5"** present in this
codebase. The naming used externally as "Cosmos 2.5 Predict 14B" corresponds to:

- **Model:** `Cosmos-1.0-Diffusion-14B-Video2World`
- **Task:** Video-to-World ("predict" = generate future from conditioning frames)
- **Pipeline class:** `DiffusionVideo2WorldGenerationPipeline`
- **Config name:** `Cosmos_1_0_Diffusion_Video2World_14B`

No Python code changes are needed — the mapping from external marketing names to internal
model names is handled entirely by `MODEL_NAME_DICT` in
`cosmos1/models/diffusion/inference/video2world.py`.
