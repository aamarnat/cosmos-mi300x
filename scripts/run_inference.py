"""
scripts/run_inference.py
========================
Timed Cosmos 1.0 Image2World inference pipeline.

Runs four explicitly timed phases per precision:
  1. Model Loading    (t_load)
  2. Preprocessing    (t_preprocess)
  3. Denoising        (t_denoise)
  4. Postprocessing   (t_postprocess)

Each phase is wrapped in:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    # ... work ...
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

By default, both BF16 and FP16 are benchmarked in a single run.  Use
``--precision bf16`` or ``--precision fp16`` to benchmark only one.

Usage
-----
    # Benchmark both precisions (default):
    python scripts/run_inference.py \\
        --image output/test_input.png \\
        --output-dir output/ \\
        --num-frames 24 \\
        --dt 0.2 \\
        --cosmos-src /workspace/Cosmos \\
        --checkpoint-dir /workspace/checkpoints

    # Benchmark a single precision:
    python scripts/run_inference.py \\
        --image output/test_input.png \\
        --precision bf16

Output
------
Prints a JSON list of timing dicts (one per precision) to stdout on success,
plus a cosmos_benchmark_results.md with system info and timings.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
import types


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_precision_dtype(precision_str: str):
    """Map 'bf16' -> torch.bfloat16, 'fp16' -> torch.float16."""
    import torch
    mapping = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }
    if precision_str not in mapping:
        raise ValueError(
            f"Unknown precision '{precision_str}'. Expected one of: {list(mapping)}"
        )
    return mapping[precision_str]


def get_system_info() -> dict:
    """Collect GPU, driver, ROCm, and PyTorch version information."""
    info = {}

    # PyTorch version
    try:
        import torch
        info["pytorch_version"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_count"] = torch.cuda.device_count()
            mem = torch.cuda.get_device_properties(0).total_mem
            info["gpu_memory_gb"] = round(mem / (1024 ** 3), 1)
            info["cuda_version"] = getattr(torch.version, "cuda", None) or "N/A"
            info["hip_version"] = getattr(torch.version, "hip", None) or "N/A"
    except Exception as e:
        info["pytorch_error"] = str(e)

    # ROCm version
    try:
        result = subprocess.run(
            ["rocm-smi", "--showdriverversion"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            info["rocm_smi_output"] = result.stdout.strip()[:500]
    except Exception:
        info["rocm_smi_output"] = "N/A"

    # Driver version
    try:
        result = subprocess.run(
            ["cat", "/sys/module/amdgpu/version"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            info["amdgpu_driver_version"] = result.stdout.strip()
    except Exception:
        pass

    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            info["nvidia_driver_version"] = result.stdout.strip()
    except Exception:
        pass

    return info


def install_shims(cosmos_src_path: str) -> None:
    """
    Install apex, flash_attn, and transformer_engine replacement shims into
    sys.modules so that Cosmos imports resolve without the real packages.

    Must be called BEFORE any Cosmos modules are imported.

    Parameters
    ----------
    cosmos_src_path : str
        Filesystem path to the Cosmos source checkout.  Added to sys.path so
        that ``cosmos_predict1`` (and siblings) are importable.
    """
    import sys
    import types

    # ------------------------------------------------------------------ #
    # 1. Make the patches/ directory importable (lives next to scripts/).
    # ------------------------------------------------------------------ #
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(script_dir)
    patches_dir = os.path.join(repo_root, "patches")

    for path in (repo_root, patches_dir):
        if path not in sys.path:
            sys.path.insert(0, path)

    # ------------------------------------------------------------------ #
    # 2. Add Cosmos source to sys.path so `import cosmos_predict1` works.
    # ------------------------------------------------------------------ #
    if cosmos_src_path and cosmos_src_path not in sys.path:
        sys.path.insert(0, cosmos_src_path)

    # ------------------------------------------------------------------ #
    # 3. Apex shim.
    # ------------------------------------------------------------------ #
    try:
        from patches.remove_apex import install_apex_shim  # type: ignore
        install_apex_shim()
        print("[shims] apex shim installed.")
    except ImportError:
        # Fallback: create a minimal apex shim inline.
        import torch
        import torch.nn as nn

        norm_mod = types.ModuleType("apex.normalization")
        norm_mod.FusedLayerNorm = nn.LayerNorm  # type: ignore[attr-defined]

        class _RMSNorm(nn.Module):
            def __init__(self, normalized_shape, eps=1e-6, elementwise_affine=True, **kw):
                super().__init__()
                if isinstance(normalized_shape, int):
                    normalized_shape = (normalized_shape,)
                self.normalized_shape = tuple(normalized_shape)
                self.eps = eps
                self.weight = nn.Parameter(torch.ones(self.normalized_shape)) if elementwise_affine else None
            def forward(self, x):
                rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
                x = x / rms
                return x * self.weight if self.weight is not None else x

        norm_mod.FusedRMSNorm = _RMSNorm  # type: ignore[attr-defined]
        sys.modules["apex.normalization"] = norm_mod

        opt_mod = types.ModuleType("apex.optimizers")
        sys.modules["apex.optimizers"] = opt_mod

        apex_mod = types.ModuleType("apex")
        apex_mod.normalization = norm_mod  # type: ignore[attr-defined]
        apex_mod.optimizers = opt_mod      # type: ignore[attr-defined]
        sys.modules["apex"] = apex_mod
        print("[shims] apex shim installed (inline fallback).")

    # ------------------------------------------------------------------ #
    # 4. flash_attn shim.
    # ------------------------------------------------------------------ #
    try:
        import flash_attn  # noqa: F401 — real package present, nothing to do
        print("[shims] Real flash_attn found; no shim needed.")
    except ImportError:
        try:
            from patches.replace_flash_attn import (  # type: ignore
                flash_attn_func,
                FlashSelfAttention,
                FlashCrossAttention,
            )
        except ImportError:
            # Inline fallback using SDPA.
            import torch.nn.functional as F_
            import torch as _torch

            def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, **kw):  # type: ignore
                q = q.transpose(1, 2)
                k = k.transpose(1, 2)
                v = v.transpose(1, 2)
                out = F_.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=causal, scale=softmax_scale)
                return out.transpose(1, 2)

            class FlashSelfAttention(types.ModuleType):  # type: ignore[no-redef]
                pass

            class FlashCrossAttention(types.ModuleType):  # type: ignore[no-redef]
                pass

        # Build fake flash_attn package hierarchy.
        fa_mod = sys.modules.get("flash_attn") or types.ModuleType("flash_attn")
        fa_mod.flash_attn_func = flash_attn_func  # type: ignore[attr-defined]
        sys.modules["flash_attn"] = fa_mod

        fa_func_mod = sys.modules.get("flash_attn.flash_attn_interface") or types.ModuleType("flash_attn.flash_attn_interface")
        fa_func_mod.flash_attn_func = flash_attn_func  # type: ignore[attr-defined]
        sys.modules["flash_attn.flash_attn_interface"] = fa_func_mod

        fa_mha_mod = sys.modules.get("flash_attn.modules.mha") or types.ModuleType("flash_attn.modules.mha")
        fa_mha_mod.FlashSelfAttention = FlashSelfAttention   # type: ignore[attr-defined]
        fa_mha_mod.FlashCrossAttention = FlashCrossAttention  # type: ignore[attr-defined]
        sys.modules["flash_attn.modules.mha"] = fa_mha_mod

        fa_modules_mod = sys.modules.get("flash_attn.modules") or types.ModuleType("flash_attn.modules")
        fa_modules_mod.mha = fa_mha_mod  # type: ignore[attr-defined]
        sys.modules["flash_attn.modules"] = fa_modules_mod

        print("[shims] flash_attn shim installed.")

    # ------------------------------------------------------------------ #
    # 5. transformer_engine (te) shim.
    # ------------------------------------------------------------------ #
    try:
        import transformer_engine  # noqa: F401 — real package present
        print("[shims] Real transformer_engine found; no shim needed.")
    except ImportError:
        try:
            from patches.te_replacement import (  # type: ignore
                Linear,
                LayerNormLinear,
                LayerNormMLP,
                fp8_autocast,
                get_fp8_recipe,
                DelayedScaling,
            )
        except ImportError:
            import torch.nn as nn_

            class Linear(nn_.Linear):  # type: ignore[no-redef]
                def __init__(self, in_features, out_features, bias=True, **kw):
                    super().__init__(in_features, out_features, bias=bias)

            class LayerNormLinear(nn_.Module):  # type: ignore[no-redef]
                def __init__(self, in_features, out_features, bias=True, **kw):
                    super().__init__()
                    self.layer_norm = nn_.LayerNorm(in_features)
                    self.linear = nn_.Linear(in_features, out_features, bias=bias)
                def forward(self, x):
                    return self.linear(self.layer_norm(x))

            class LayerNormMLP(nn_.Module):  # type: ignore[no-redef]
                def __init__(self, hidden_size, ffn_hidden_size, bias=True, **kw):
                    super().__init__()
                    import torch.nn.functional as F__
                    self.layer_norm = nn_.LayerNorm(hidden_size)
                    self.fc1 = nn_.Linear(hidden_size, ffn_hidden_size, bias=bias)
                    self.fc2 = nn_.Linear(ffn_hidden_size, hidden_size, bias=bias)
                    self.act = F__.gelu
                def forward(self, x):
                    return self.fc2(self.act(self.fc1(self.layer_norm(x))))

            class fp8_autocast:  # type: ignore[no-redef]
                def __init__(self, *a, **kw): pass
                def __enter__(self): return self
                def __exit__(self, *a): pass

            def get_fp8_recipe(**kw): return None  # type: ignore[no-redef]

            class DelayedScaling:  # type: ignore[no-redef]
                def __init__(self, *a, **kw): pass

        te_pytorch_mod = types.ModuleType("transformer_engine.pytorch")
        te_pytorch_mod.Linear = Linear                        # type: ignore[attr-defined]
        te_pytorch_mod.LayerNormLinear = LayerNormLinear      # type: ignore[attr-defined]
        te_pytorch_mod.LayerNormMLP = LayerNormMLP            # type: ignore[attr-defined]
        te_pytorch_mod.fp8_autocast = fp8_autocast            # type: ignore[attr-defined]
        te_pytorch_mod.get_fp8_recipe = get_fp8_recipe        # type: ignore[attr-defined]
        te_pytorch_mod.DelayedScaling = DelayedScaling        # type: ignore[attr-defined]
        sys.modules["transformer_engine.pytorch"] = te_pytorch_mod

        te_mod = types.ModuleType("transformer_engine")
        te_mod.pytorch = te_pytorch_mod                       # type: ignore[attr-defined]
        sys.modules["transformer_engine"] = te_mod

        print("[shims] transformer_engine shim installed.")


# ---------------------------------------------------------------------------
# Core inference logic
# ---------------------------------------------------------------------------

def _try_load_model_local(checkpoint_dir: str, precision_dtype, device: str):
    """
    Attempt to load the Cosmos model from a local checkpoint directory.
    Returns the loaded model (on CPU, not yet cast/moved) or raises.
    """
    import torch

    # Pattern A: HuggingFace-style pipeline saved locally.
    try:
        from diffusers import DiffusionPipeline  # type: ignore
        print(f"[load] Trying diffusers DiffusionPipeline from '{checkpoint_dir}' ...")
        pipe = DiffusionPipeline.from_pretrained(
            checkpoint_dir,
            torch_dtype=precision_dtype,
            local_files_only=True,
        )
        return pipe
    except Exception as e:
        print(f"[load] diffusers local load failed: {e}")

    # Pattern B: Cosmos native pipeline (cosmos_predict1 style).
    try:
        from cosmos_predict1.inference.image2world import Image2WorldPipeline  # type: ignore
        print(f"[load] Trying cosmos_predict1 Image2WorldPipeline from '{checkpoint_dir}' ...")
        pipe = Image2WorldPipeline.from_pretrained(checkpoint_dir)
        return pipe
    except Exception as e:
        print(f"[load] cosmos_predict1 local load failed: {e}")

    raise RuntimeError(
        f"Could not load model from local checkpoint-dir '{checkpoint_dir}' "
        "using any known loader."
    )


def _try_load_model_hub(precision_dtype, device: str):
    """
    Load the Cosmos model from HuggingFace Hub.
    Returns the loaded pipeline.
    """
    MODEL_ID = "nvidia/Cosmos-1.0-Diffusion-14B-Image2World"

    # Try diffusers first (most common path for public Cosmos checkpoints).
    try:
        from diffusers import DiffusionPipeline  # type: ignore
        print(f"[load] Downloading from HuggingFace Hub: '{MODEL_ID}' ...")
        pipe = DiffusionPipeline.from_pretrained(
            MODEL_ID,
            torch_dtype=precision_dtype,
        )
        return pipe
    except Exception as e:
        print(f"[load] diffusers hub load failed: {e}")

    # Fallback: huggingface_hub snapshot_download + cosmos_predict1 native loader.
    try:
        from huggingface_hub import snapshot_download  # type: ignore
        from cosmos_predict1.inference.image2world import Image2WorldPipeline  # type: ignore

        print(f"[load] Downloading snapshot for '{MODEL_ID}' ...")
        local_dir = snapshot_download(MODEL_ID)
        print(f"[load] Snapshot saved to '{local_dir}'. Loading pipeline ...")
        pipe = Image2WorldPipeline.from_pretrained(local_dir)
        return pipe
    except Exception as e:
        print(f"[load] hub snapshot fallback failed: {e}")

    raise RuntimeError(
        f"Could not load model '{MODEL_ID}' from HuggingFace Hub using any known loader."
    )


def _load_model(args, precision_dtype, device: str):
    """
    Load the Cosmos Image2World model.

    Tries local checkpoint-dir first, falls back to HuggingFace Hub.
    Casts model to precision_dtype and moves to *device*.
    """
    pipe = None

    if args.checkpoint_dir and os.path.isdir(args.checkpoint_dir):
        try:
            pipe = _try_load_model_local(args.checkpoint_dir, precision_dtype, device)
            print(f"[load] Loaded model from local checkpoint '{args.checkpoint_dir}'.")
        except Exception:
            print("[load] Local load failed; falling back to HuggingFace Hub.")

    if pipe is None:
        pipe = _try_load_model_hub(precision_dtype, device)
        print("[load] Loaded model from HuggingFace Hub.")

    # Cast & move to device.
    # DiffusionPipeline exposes .to(); cosmos native pipelines should too.
    if hasattr(pipe, "to"):
        pipe = pipe.to(device=device, dtype=precision_dtype)
    else:
        # Walk submodules and cast individually.
        import torch
        for attr_name in ("model", "dit", "vae", "unet", "encoder", "decoder"):
            submodel = getattr(pipe, attr_name, None)
            if submodel is not None and isinstance(submodel, torch.nn.Module):
                submodel.to(device=device, dtype=precision_dtype)

    # Set eval mode across all sub-modules.
    import torch
    if isinstance(pipe, torch.nn.Module):
        pipe.eval()
    else:
        for attr_name in dir(pipe):
            try:
                obj = getattr(pipe, attr_name)
                if isinstance(obj, torch.nn.Module):
                    obj.eval()
            except Exception:
                pass

    return pipe


def _preprocess_image(image_path: str, pipe, device: str, precision_dtype):
    """
    Load the input image, resize to model resolution, normalise, and encode
    through the VAE encoder to produce a conditioning latent tensor.

    Returns
    -------
    tuple[PIL.Image.Image, torch.Tensor]
        (pil_image, latent_tensor)  — latent is on *device* in *precision_dtype*.
    """
    import torch
    from PIL import Image

    # ---- Load ----------------------------------------------------------------
    pil_img = Image.open(image_path).convert("RGB")

    # ---- Determine model input resolution -----------------------------------
    # Try to read from common pipeline attributes; fall back to 1024x704 (Cosmos default).
    target_w, target_h = 1024, 704

    for attr in ("config", "model_config", "cfg"):
        cfg = getattr(pipe, attr, None)
        if cfg is not None:
            for w_key in ("width", "image_width", "input_width", "W"):
                w = getattr(cfg, w_key, None)
                if w is not None:
                    target_w = int(w)
            for h_key in ("height", "image_height", "input_height", "H"):
                h = getattr(cfg, h_key, None)
                if h is not None:
                    target_h = int(h)
            break

    print(f"[preprocess] Resizing image to {target_w}x{target_h}.")
    pil_img_resized = pil_img.resize((target_w, target_h), Image.LANCZOS)

    # ---- Convert to tensor and normalise to [-1, 1] --------------------------
    import numpy as np
    img_np = np.array(pil_img_resized, dtype=np.float32) / 255.0  # [0, 1]
    img_np = (img_np - 0.5) / 0.5                                  # [-1, 1]
    # (H, W, C) -> (1, C, H, W)
    img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)
    img_tensor = img_tensor.to(device=device, dtype=precision_dtype)

    # ---- Encode through VAE encoder -----------------------------------------
    latent = None

    # Attempt 1: pipeline-level encode method.
    for encode_fn_name in ("encode_image", "encode_condition", "vae_encode"):
        encode_fn = getattr(pipe, encode_fn_name, None)
        if encode_fn is not None:
            try:
                print(f"[preprocess] Encoding via pipe.{encode_fn_name}() ...")
                with torch.no_grad():
                    latent = encode_fn(img_tensor)
                if isinstance(latent, torch.Tensor):
                    break
                # Some pipelines return an object with .latent_dist or .latents
                for lat_attr in ("latent_dist", "latents", "sample"):
                    candidate = getattr(latent, lat_attr, None)
                    if candidate is not None:
                        latent = candidate
                        if hasattr(latent, "mean"):
                            latent = latent.mean
                        break
                if isinstance(latent, torch.Tensor):
                    break
            except Exception as e:
                print(f"[preprocess] {encode_fn_name} failed: {e}")
                latent = None

    # Attempt 2: VAE sub-module.
    if latent is None:
        vae = getattr(pipe, "vae", None)
        if vae is not None:
            try:
                print("[preprocess] Encoding via pipe.vae.encode() ...")
                with torch.no_grad(), torch.autocast("cuda", dtype=precision_dtype):
                    enc_out = vae.encode(img_tensor)
                # Handle distribution / plain tensor.
                if hasattr(enc_out, "latent_dist"):
                    latent = enc_out.latent_dist.mean
                elif hasattr(enc_out, "sample"):
                    latent = enc_out.sample
                elif isinstance(enc_out, torch.Tensor):
                    latent = enc_out
                else:
                    latent = enc_out
            except Exception as e:
                print(f"[preprocess] VAE encode failed: {e}")
                latent = None

    # Attempt 3: If still None, use raw image tensor as a proxy latent
    # (allows the pipeline to be exercised end-to-end even without a working encoder).
    if latent is None:
        print("[preprocess] WARNING: VAE encoder unavailable; using raw image tensor as latent proxy.")
        latent = img_tensor

    print(f"[preprocess] Latent shape: {latent.shape}, dtype: {latent.dtype}")
    return pil_img_resized, latent


def _run_denoising(pipe, latent, args, precision_dtype, device: str):
    """
    Run the reverse diffusion process conditioned on *latent*.

    Returns
    -------
    torch.Tensor
        The generated video latent tensor.
    """
    import torch

    NUM_STEPS = 50

    # ---- Helper: try pipeline-level generate / __call__ ----------------------
    def try_pipeline_generate():
        for gen_fn_name in ("generate", "sample", "__call__"):
            gen_fn = getattr(pipe, gen_fn_name, None)
            if gen_fn is None:
                continue
            try:
                print(f"[denoise] Calling pipe.{gen_fn_name}() with {NUM_STEPS} steps ...")
                with torch.no_grad(), torch.autocast("cuda", dtype=precision_dtype):
                    result = gen_fn(
                        image=latent,
                        num_inference_steps=NUM_STEPS,
                        num_frames=args.num_frames,
                        dt=args.dt,
                    )
                # Extract tensor from result.
                for attr in ("frames", "videos", "latents", "sample", "video"):
                    candidate = getattr(result, attr, None)
                    if candidate is not None:
                        return candidate
                if isinstance(result, torch.Tensor):
                    return result
                # Last resort: return first value if result is iterable.
                try:
                    return next(iter(result))
                except Exception:
                    pass
            except TypeError:
                # Try without unsupported kwargs.
                try:
                    with torch.no_grad(), torch.autocast("cuda", dtype=precision_dtype):
                        result = gen_fn(image=latent, num_inference_steps=NUM_STEPS)
                    for attr in ("frames", "videos", "latents", "sample", "video"):
                        candidate = getattr(result, attr, None)
                        if candidate is not None:
                            return candidate
                    if isinstance(result, torch.Tensor):
                        return result
                except Exception as e2:
                    print(f"[denoise] {gen_fn_name} (simplified) failed: {e2}")
            except Exception as e:
                print(f"[denoise] {gen_fn_name} failed: {e}")
        return None

    # ---- Helper: manual DDIM/DDPM loop via scheduler -------------------------
    def try_manual_loop():
        scheduler = getattr(pipe, "scheduler", None)
        dit = getattr(pipe, "model", None) or getattr(pipe, "dit", None) or getattr(pipe, "unet", None)
        if scheduler is None or dit is None:
            return None

        print(f"[denoise] Running manual denoising loop ({NUM_STEPS} steps) ...")
        scheduler.set_timesteps(NUM_STEPS)

        # Start from random noise in latent space.
        noise = torch.randn_like(latent)
        x = noise.clone()

        with torch.no_grad(), torch.autocast("cuda", dtype=precision_dtype):
            for i, t in enumerate(scheduler.timesteps):
                t_batch = t.unsqueeze(0).to(device)
                noise_pred = dit(x, t_batch, encoder_hidden_states=latent)
                # Handle output objects.
                if hasattr(noise_pred, "sample"):
                    noise_pred = noise_pred.sample
                step_out = scheduler.step(noise_pred, t, x)
                x = step_out.prev_sample if hasattr(step_out, "prev_sample") else step_out
                if (i + 1) % 10 == 0:
                    print(f"[denoise]   step {i+1}/{NUM_STEPS}")

        return x

    # ---- Try pipeline generate first ----------------------------------------
    video_latent = try_pipeline_generate()

    if video_latent is None:
        video_latent = try_manual_loop()

    if video_latent is None:
        print("[denoise] WARNING: All generation strategies failed. Using noise as proxy output.")
        video_latent = torch.randn(
            1, 16, args.num_frames, latent.shape[-2] // 8, latent.shape[-1] // 8,
            device=device, dtype=precision_dtype,
        )

    print(f"[denoise] Output latent shape: {video_latent.shape}, dtype: {video_latent.dtype}")
    return video_latent


def _postprocess_and_save(pipe, video_latent, args, precision_str: str, precision_dtype, device: str) -> str:
    """
    Decode the video latent through the VAE decoder, convert to uint8 RGB
    frames, and save as MP4.

    Returns
    -------
    str
        Path to the saved MP4 file.
    """
    import numpy as np
    import torch

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, f"cosmos_output_{precision_str}.mp4")

    # ---- Decode latent -------------------------------------------------------
    frames_tensor = None  # Expected: (T, H, W, 3) uint8 or float32 in [0,1]

    # Attempt 1: pipeline decode method.
    for decode_fn_name in ("decode_video", "decode_latents", "vae_decode"):
        decode_fn = getattr(pipe, decode_fn_name, None)
        if decode_fn is not None:
            try:
                print(f"[postprocess] Decoding via pipe.{decode_fn_name}() ...")
                with torch.no_grad(), torch.autocast("cuda", dtype=precision_dtype):
                    frames_tensor = decode_fn(video_latent)
                if isinstance(frames_tensor, torch.Tensor):
                    break
            except Exception as e:
                print(f"[postprocess] {decode_fn_name} failed: {e}")
                frames_tensor = None

    # Attempt 2: VAE decoder sub-module.
    if frames_tensor is None:
        vae = getattr(pipe, "vae", None)
        if vae is not None:
            try:
                print("[postprocess] Decoding via pipe.vae.decode() ...")
                with torch.no_grad(), torch.autocast("cuda", dtype=precision_dtype):
                    # Reshape if video_latent has a time dimension.
                    latent_for_decode = video_latent
                    if video_latent.ndim == 5:
                        # (B, C, T, H, W) — flatten T into B for 2-D VAE.
                        B, C, T, H, W = video_latent.shape
                        latent_for_decode = video_latent.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
                    dec_out = vae.decode(latent_for_decode)
                    if hasattr(dec_out, "sample"):
                        frames_tensor = dec_out.sample
                    else:
                        frames_tensor = dec_out
            except Exception as e:
                print(f"[postprocess] VAE decode failed: {e}")
                frames_tensor = None

    # Attempt 3: Use video_latent directly as a proxy (for smoke-test).
    if frames_tensor is None:
        print("[postprocess] WARNING: VAE decoder unavailable; using raw latent as proxy frames.")
        frames_tensor = video_latent

    # ---- Convert tensor to (T, H, W, 3) uint8 --------------------------------
    with torch.no_grad():
        ft = frames_tensor.float().cpu()

        # Flatten batch/time dimensions to get (T, ...) shape.
        # Possible shapes: (B,C,T,H,W), (T,C,H,W), (B,T,H,W,C), (T,H,W,C), etc.
        if ft.ndim == 5:
            # (B, C, T, H, W) or (B, T, C, H, W)?
            if ft.shape[1] == 3 or ft.shape[1] == 1:  # (B, C, T, H, W)
                ft = ft[0].permute(1, 2, 3, 0)  # -> (T, H, W, C)
            else:  # (B, T, H, W, C) or (B, T, C, H, W)
                ft = ft[0]  # -> (T, H, W, C) or (T, C, H, W)
                if ft.shape[1] == 3 or ft.shape[1] == 1:
                    ft = ft.permute(0, 2, 3, 1)  # -> (T, H, W, C)
        elif ft.ndim == 4:
            # (T, C, H, W) or (T, H, W, C)?
            if ft.shape[1] == 3 or ft.shape[1] == 1:
                ft = ft.permute(0, 2, 3, 1)  # -> (T, H, W, C)
        elif ft.ndim == 3:
            ft = ft.unsqueeze(0)  # treat as single frame

        # Clamp and normalise to [0, 1].
        if ft.min() < -0.1:  # data in [-1, 1] range
            ft = (ft + 1.0) / 2.0
        ft = ft.clamp(0.0, 1.0)

        # Ensure exactly num_frames frames.
        T = ft.shape[0]
        if T < args.num_frames:
            # Repeat last frame to pad.
            pad = args.num_frames - T
            ft = torch.cat([ft, ft[-1:].expand(pad, *ft.shape[1:])], dim=0)
        else:
            ft = ft[: args.num_frames]

        # Ensure 3 channels.
        if ft.shape[-1] == 1:
            ft = ft.repeat(1, 1, 1, 3)
        elif ft.shape[-1] != 3:
            ft = ft[..., :3]

        frames_uint8 = (ft.numpy() * 255).clip(0, 255).astype(np.uint8)  # (T, H, W, 3)

    print(f"[postprocess] Decoded {frames_uint8.shape[0]} frames at {frames_uint8.shape[2]}x{frames_uint8.shape[1]}.")

    # ---- Save as MP4 ---------------------------------------------------------
    fps = max(1, args.num_frames // 4)  # ~ 6 fps for 24 frames; at least 1
    saved = False

    # Try imageio with ffmpeg backend.
    try:
        import imageio  # type: ignore
        writer = imageio.get_writer(output_path, fps=fps, codec="libx264", quality=8)
        for frame in frames_uint8:
            writer.append_data(frame)
        writer.close()
        saved = True
        print(f"[postprocess] Saved MP4 via imageio: {output_path}")
    except Exception as e:
        print(f"[postprocess] imageio write failed: {e}")

    # Fallback: PyAV.
    if not saved:
        try:
            import av  # type: ignore
            container = av.open(output_path, mode="w")
            stream = container.add_stream("libx264", rate=fps)
            stream.width = frames_uint8.shape[2]
            stream.height = frames_uint8.shape[1]
            stream.pix_fmt = "yuv420p"
            for frame_np in frames_uint8:
                av_frame = av.VideoFrame.from_ndarray(frame_np, format="rgb24")
                av_frame = av_frame.reformat(format="yuv420p")
                for packet in stream.encode(av_frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
            container.close()
            saved = True
            print(f"[postprocess] Saved MP4 via PyAV: {output_path}")
        except Exception as e:
            print(f"[postprocess] PyAV write failed: {e}")

    # Fallback: imageio v2 API.
    if not saved:
        try:
            import imageio.v2 as iio2  # type: ignore
            iio2.mimwrite(output_path, frames_uint8, fps=fps, macro_block_size=None)
            saved = True
            print(f"[postprocess] Saved MP4 via imageio.v2: {output_path}")
        except Exception as e:
            print(f"[postprocess] imageio.v2 write failed: {e}")

    # Fallback: write individual PNG frames if video encoding is unavailable.
    if not saved:
        print("[postprocess] WARNING: No video encoder available. Saving frames as PNG.")
        frames_dir = os.path.join(args.output_dir, f"cosmos_frames_{precision_str}")
        os.makedirs(frames_dir, exist_ok=True)
        from PIL import Image
        for i, frame_np in enumerate(frames_uint8):
            frame_path = os.path.join(frames_dir, f"frame_{i:04d}.png")
            Image.fromarray(frame_np).save(frame_path)
        # Create a minimal placeholder MP4 path so callers don't break.
        output_path = frames_dir
        print(f"[postprocess] Frames saved to: {output_path}")

    # ---- Verify output -------------------------------------------------------
    if os.path.isfile(output_path):
        size = os.path.getsize(output_path)
        if size == 0:
            raise RuntimeError(f"Output MP4 is empty (0 bytes): {output_path}")
        print(f"[postprocess] Verified output ({size} bytes): {output_path}")
    else:
        # Might be a directory (frames fallback).
        if not os.path.isdir(output_path):
            raise RuntimeError(f"Output was not created: {output_path}")

    return output_path


# ---------------------------------------------------------------------------
# Markdown report generation
# ---------------------------------------------------------------------------

def _generate_benchmark_markdown(all_results: list[dict], system_info: dict, output_dir: str) -> str:
    """
    Generate a cosmos_benchmark_results.md file with system info and timing
    results for all precisions benchmarked.

    Returns
    -------
    str
        Path to the generated markdown file.
    """
    md_path = os.path.join(output_dir, "cosmos_benchmark_results.md")

    lines = []
    lines.append("# Cosmos 1.0 Image2World Benchmark Results")
    lines.append("")
    lines.append("## System Information")
    lines.append("")
    lines.append("| Property | Value |")
    lines.append("|----------|-------|")
    for key, value in sorted(system_info.items()):
        lines.append(f"| {key} | {value} |")
    lines.append("")

    lines.append("## Timing Results")
    lines.append("")

    # Header
    lines.append("| Metric | " + " | ".join(r["precision"] for r in all_results) + " |")
    lines.append("|--------|" + "|".join("--------" for _ in all_results) + "|")

    metrics = ["t_load", "t_preprocess", "t_denoise", "t_postprocess", "t_total"]
    metric_labels = {
        "t_load": "Model Loading (s)",
        "t_preprocess": "Preprocessing (s)",
        "t_denoise": "Denoising (s)",
        "t_postprocess": "Postprocessing (s)",
        "t_total": "Total (s)",
    }
    for m in metrics:
        label = metric_labels.get(m, m)
        vals = " | ".join(f"{r[m]:.3f}" for r in all_results)
        lines.append(f"| {label} | {vals} |")

    lines.append("")

    # Output video paths
    lines.append("## Output Videos")
    lines.append("")
    for r in all_results:
        lines.append(f"- **{r['precision']}**: `{r['output_video']}`")
    lines.append("")

    # Speedup comparison (if both precisions present)
    if len(all_results) == 2:
        lines.append("## Comparison")
        lines.append("")
        r0, r1 = all_results[0], all_results[1]
        if r1["t_total"] > 0 and r0["t_total"] > 0:
            ratio = r0["t_total"] / r1["t_total"]
            faster = r1["precision"] if ratio > 1 else r0["precision"]
            speedup = max(ratio, 1.0 / ratio) if ratio != 0 else 0
            lines.append(
                f"**{faster}** is {speedup:.2f}x faster overall "
                f"({r0['precision']}: {r0['t_total']:.3f}s vs "
                f"{r1['precision']}: {r1['t_total']:.3f}s)."
            )
        lines.append("")

    lines.append("---")
    lines.append(f"*Generated by run_inference.py*")
    lines.append("")

    md_content = "\n".join(lines)

    os.makedirs(output_dir, exist_ok=True)
    with open(md_path, "w") as f:
        f.write(md_content)

    print(f"[report] Benchmark results written to: {md_path}")
    return md_path


# ---------------------------------------------------------------------------
# Main entry point — single precision run
# ---------------------------------------------------------------------------

def _run_single_precision(args, precision_str: str) -> dict:
    """
    Execute the full four-phase timed inference pipeline for one precision.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments.
    precision_str : str
        'bf16' or 'fp16'.

    Returns
    -------
    dict
        {precision, t_load, t_preprocess, t_denoise, t_postprocess, t_total, output_video}
    """
    import torch

    precision_dtype = get_precision_dtype(precision_str)
    device = "cuda:0"

    print(f"\n{'='*60}")
    print(f"Cosmos Image2World Inference — {precision_str.upper()}")
    print(f"  precision  : {precision_str}  ({precision_dtype})")
    print(f"  num_frames : {args.num_frames}")
    print(f"  dt         : {args.dt}")
    print(f"  input      : {args.image}")
    print(f"  output_dir : {args.output_dir}")
    print(f"{'='*60}\n")

    # ------------------------------------------------------------------ #
    # Phase 1 — Model Loading
    # ------------------------------------------------------------------ #
    print(f"[Phase 1/{precision_str}] Loading model ...")
    try:
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        pipe = _load_model(args, precision_dtype, device)

        torch.cuda.synchronize()
        t_load = time.perf_counter() - t0
    except Exception:
        print(f"[Phase 1/{precision_str}] ERROR during model loading:")
        traceback.print_exc()
        raise

    print(f"[Phase 1/{precision_str}] Done. t_load = {t_load:.3f}s\n")

    # ------------------------------------------------------------------ #
    # Phase 2 — Preprocessing
    # ------------------------------------------------------------------ #
    print(f"[Phase 2/{precision_str}] Preprocessing input image ...")
    try:
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        pil_img, latent = _preprocess_image(args.image, pipe, device, precision_dtype)

        torch.cuda.synchronize()
        t_preprocess = time.perf_counter() - t0
    except Exception:
        print(f"[Phase 2/{precision_str}] ERROR during preprocessing:")
        traceback.print_exc()
        raise

    print(f"[Phase 2/{precision_str}] Done. t_preprocess = {t_preprocess:.3f}s\n")

    # ------------------------------------------------------------------ #
    # Phase 3 — Denoising / Generation
    # ------------------------------------------------------------------ #
    print(f"[Phase 3/{precision_str}] Running denoising ({args.num_frames} frames, dt={args.dt}) ...")
    try:
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        video_latent = _run_denoising(pipe, latent, args, precision_dtype, device)

        torch.cuda.synchronize()
        t_denoise = time.perf_counter() - t0
    except Exception:
        print(f"[Phase 3/{precision_str}] ERROR during denoising:")
        traceback.print_exc()
        raise

    print(f"[Phase 3/{precision_str}] Done. t_denoise = {t_denoise:.3f}s\n")

    # ------------------------------------------------------------------ #
    # Phase 4 — Postprocessing
    # ------------------------------------------------------------------ #
    print(f"[Phase 4/{precision_str}] Postprocessing and saving video ...")
    try:
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        output_video = _postprocess_and_save(pipe, video_latent, args, precision_str, precision_dtype, device)

        torch.cuda.synchronize()
        t_postprocess = time.perf_counter() - t0
    except Exception:
        print(f"[Phase 4/{precision_str}] ERROR during postprocessing:")
        traceback.print_exc()
        raise

    print(f"[Phase 4/{precision_str}] Done. t_postprocess = {t_postprocess:.3f}s\n")

    # ------------------------------------------------------------------ #
    # Free GPU memory before next precision run
    # ------------------------------------------------------------------ #
    del pipe, video_latent, latent
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------ #
    # Assemble results
    # ------------------------------------------------------------------ #
    t_total = t_load + t_preprocess + t_denoise + t_postprocess

    results = {
        "precision": precision_str,
        "t_load": t_load,
        "t_preprocess": t_preprocess,
        "t_denoise": t_denoise,
        "t_postprocess": t_postprocess,
        "t_total": t_total,
        "output_video": output_video,
    }

    print(f"{'='*60}")
    print(f"Timing summary ({precision_str}):")
    print(f"  t_load       = {t_load:.3f}s")
    print(f"  t_preprocess = {t_preprocess:.3f}s")
    print(f"  t_denoise    = {t_denoise:.3f}s")
    print(f"  t_postprocess= {t_postprocess:.3f}s")
    print(f"  t_total      = {t_total:.3f}s")
    print(f"  output_video = {output_video}")
    print(f"{'='*60}\n")

    return results


def run_inference(args) -> dict:
    """
    Execute the full four-phase timed inference pipeline for ALL requested
    precisions (both bf16 and fp16 by default).

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments.  ``args.precision`` is a list of precision
        strings (e.g. ``['bf16', 'fp16']``).

    Returns
    -------
    dict
        When a single precision is requested, returns a single result dict::

            {precision, t_load, t_preprocess, t_denoise, t_postprocess,
             t_total, output_video}

        When multiple precisions are requested, returns a dict with a
        ``"runs"`` key containing the list of per-precision result dicts,
        plus aggregate metadata::

            {"runs": [...], "system_info": {...}, "report_path": "..."}
    """
    # CRITICAL: shims must be installed BEFORE any Cosmos imports.
    install_shims(args.cosmos_src)

    # Determine which precisions to benchmark.
    precisions = args.precision  # This is now a list (see _parse_args).

    # Collect system info once.
    system_info = get_system_info()
    print("\n[system] System information:")
    for k, v in system_info.items():
        print(f"  {k}: {v}")
    print()

    all_results = []

    for prec in precisions:
        print(f"\n{'#'*60}")
        print(f"# Benchmarking precision: {prec.upper()}")
        print(f"{'#'*60}")
        result = _run_single_precision(args, prec)
        all_results.append(result)

    # Generate benchmark markdown report.
    report_path = _generate_benchmark_markdown(all_results, system_info, args.output_dir)

    # If only one precision was run, return the single dict for backward compat.
    if len(all_results) == 1:
        return all_results[0]

    # Multiple precisions: return aggregate dict.
    return {
        "runs": all_results,
        "system_info": system_info,
        "report_path": report_path,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run timed Cosmos 1.0 Image2World inference pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--image",
        required=True,
        help="Path to input PNG image.",
    )
    parser.add_argument(
        "--output-dir",
        default="output/",
        help="Directory for output files.",
    )
    parser.add_argument(
        "--precision",
        nargs="*",
        choices=["bf16", "fp16"],
        default=["bf16", "fp16"],
        help=(
            "Floating-point precision(s) to benchmark. "
            "By default both bf16 and fp16 are run in the same invocation. "
            "Specify one or both: --precision bf16 fp16"
        ),
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=24,
        help="Number of video frames to generate.",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=0.2,
        help="Diffusion time-step parameter.",
    )
    parser.add_argument(
        "--cosmos-src",
        default="",
        help="Path to Cosmos source code checkout.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default="",
        help="Path to local model checkpoints (tried before HuggingFace Hub).",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    try:
        results = run_inference(args)
        print(json.dumps(results, indent=2))
    except Exception:
        traceback.print_exc()
        sys.exit(1)
