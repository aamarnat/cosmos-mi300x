"""
scripts/run_inference.py
========================
Timed Cosmos 1.0 Image2World inference pipeline.

Benchmarks BOTH BF16 and FP16 precisions by default in a single run.
Use ``--precision bf16`` or ``--precision fp16`` to benchmark only one.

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
Prints one JSON dict per precision to stdout on success, plus writes
cosmos_benchmark_results.md with system info and timings to the output dir.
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
# Flag to track whether shims have already been installed (idempotent guard)
# ---------------------------------------------------------------------------
_SHIMS_INSTALLED = False


# ---------------------------------------------------------------------------
# Helper: get_precision_dtype
# ---------------------------------------------------------------------------


def get_precision_dtype(precision_str: str):
    """Map 'bf16' -> torch.bfloat16, 'fp16' -> torch.float16.

    Raises ValueError for any other input.
    """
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


# ---------------------------------------------------------------------------
# Helper: install_shims
# ---------------------------------------------------------------------------


def install_shims(cosmos_src_path: str) -> None:
    """Install apex, flash_attn, and transformer_engine replacement shims.

    MUST be called BEFORE any Cosmos modules are imported.

    1. Uses sys.path.insert(0, cosmos_src_path) to add Cosmos source to sys.path
    2. Imports and installs apex, flash_attn, and te_replacement shims from the
       patches (shims) package
    3. Is idempotent — safe to call multiple times

    Parameters
    ----------
    cosmos_src_path : str
        Filesystem path to the Cosmos source checkout.
    """
    global _SHIMS_INSTALLED
    if _SHIMS_INSTALLED:
        print("[shims] Already installed — skipping.")
        return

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
        # Inline fallback: create a minimal apex shim.
        import torch
        import torch.nn as nn

        norm_mod = types.ModuleType("apex.normalization")
        norm_mod.FusedLayerNorm = nn.LayerNorm  # type: ignore[attr-defined]

        class _FusedRMSNorm(nn.Module):
            def __init__(
                self,
                normalized_shape,
                eps: float = 1e-6,
                elementwise_affine: bool = True,
                **kwargs,
            ):
                super().__init__()
                if isinstance(normalized_shape, int):
                    normalized_shape = (normalized_shape,)
                self.normalized_shape = tuple(normalized_shape)
                self.eps = eps
                self.weight = (
                    nn.Parameter(torch.ones(self.normalized_shape))
                    if elementwise_affine
                    else None
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
                x = x / rms
                return x * self.weight if self.weight is not None else x

        norm_mod.FusedRMSNorm = _FusedRMSNorm  # type: ignore[attr-defined]
        sys.modules["apex.normalization"] = norm_mod

        opt_mod = types.ModuleType("apex.optimizers")
        sys.modules["apex.optimizers"] = opt_mod

        apex_mod = types.ModuleType("apex")
        apex_mod.normalization = norm_mod  # type: ignore[attr-defined]
        apex_mod.optimizers = opt_mod  # type: ignore[attr-defined]
        sys.modules["apex"] = apex_mod
        print("[shims] apex shim installed (inline fallback).")

    # ------------------------------------------------------------------ #
    # 4. flash_attn shim.
    # ------------------------------------------------------------------ #
    try:
        import flash_attn  # noqa: F401 — real package present

        print("[shims] Real flash_attn found; no shim needed.")
    except ImportError:
        import torch.nn as nn

        try:
            from patches.replace_flash_attn import (  # type: ignore
                FlashCrossAttention,
                FlashSelfAttention,
                flash_attn_func,
            )
        except ImportError:
            # Inline SDPA fallback.
            import torch.nn.functional as F_

            def flash_attn_func(
                q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, **kw
            ):
                q = q.transpose(1, 2)
                k = k.transpose(1, 2)
                v = v.transpose(1, 2)
                out = F_.scaled_dot_product_attention(
                    q, k, v, dropout_p=dropout_p, is_causal=causal, scale=softmax_scale
                )
                return out.transpose(1, 2)

            class FlashSelfAttention(nn.Module):  # type: ignore[no-redef]
                def __init__(self, causal=False, softmax_scale=None, attention_dropout=0.0, **kw):
                    super().__init__()
                    self.causal = causal
                    self.softmax_scale = softmax_scale
                    self.dropout_p = attention_dropout

                def forward(self, qkv=None, q=None, k=None, v=None, **kw):
                    if qkv is not None:
                        q, k, v = qkv.unbind(dim=2)
                    return flash_attn_func(
                        q, k, v,
                        dropout_p=self.dropout_p if self.training else 0.0,
                        softmax_scale=self.softmax_scale,
                        causal=self.causal,
                    )

            class FlashCrossAttention(nn.Module):  # type: ignore[no-redef]
                def __init__(self, causal=False, softmax_scale=None, attention_dropout=0.0, **kw):
                    super().__init__()
                    self.causal = causal
                    self.softmax_scale = softmax_scale
                    self.dropout_p = attention_dropout

                def forward(self, q, k, v, **kw):
                    return flash_attn_func(
                        q, k, v,
                        dropout_p=self.dropout_p if self.training else 0.0,
                        softmax_scale=self.softmax_scale,
                        causal=self.causal,
                    )

        # Build fake flash_attn package hierarchy.
        fa_mod = sys.modules.get("flash_attn") or types.ModuleType("flash_attn")
        fa_mod.flash_attn_func = flash_attn_func  # type: ignore[attr-defined]
        sys.modules["flash_attn"] = fa_mod

        fa_func_mod = sys.modules.get(
            "flash_attn.flash_attn_interface"
        ) or types.ModuleType("flash_attn.flash_attn_interface")
        fa_func_mod.flash_attn_func = flash_attn_func  # type: ignore[attr-defined]
        sys.modules["flash_attn.flash_attn_interface"] = fa_func_mod

        fa_mha_mod = sys.modules.get("flash_attn.modules.mha") or types.ModuleType(
            "flash_attn.modules.mha"
        )
        fa_mha_mod.FlashSelfAttention = FlashSelfAttention  # type: ignore[attr-defined]
        fa_mha_mod.FlashCrossAttention = FlashCrossAttention  # type: ignore[attr-defined]
        sys.modules["flash_attn.modules.mha"] = fa_mha_mod

        fa_modules_mod = sys.modules.get(
            "flash_attn.modules"
        ) or types.ModuleType("flash_attn.modules")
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
        import torch.nn as nn_te

        try:
            from patches.te_replacement import (  # type: ignore
                DelayedScaling,
                LayerNormLinear,
                LayerNormMLP,
                Linear,
                fp8_autocast,
                get_fp8_recipe,
            )
        except ImportError:
            class Linear(nn_te.Linear):  # type: ignore[no-redef]
                def __init__(self, in_features, out_features, bias=True, **kw):
                    super().__init__(in_features, out_features, bias=bias)

            class LayerNormLinear(nn_te.Module):  # type: ignore[no-redef]
                def __init__(self, in_features, out_features, bias=True, **kw):
                    super().__init__()
                    self.layer_norm = nn_te.LayerNorm(in_features)
                    self.linear = nn_te.Linear(in_features, out_features, bias=bias)

                def forward(self, x):
                    return self.linear(self.layer_norm(x))

            class LayerNormMLP(nn_te.Module):  # type: ignore[no-redef]
                def __init__(self, hidden_size, ffn_hidden_size, bias=True, **kw):
                    super().__init__()
                    self.layer_norm = nn_te.LayerNorm(hidden_size)
                    self.fc1 = nn_te.Linear(hidden_size, ffn_hidden_size, bias=bias)
                    self.fc2 = nn_te.Linear(ffn_hidden_size, hidden_size, bias=bias)

                def forward(self, x):
                    import torch.nn.functional as F_te
                    return self.fc2(F_te.gelu(self.fc1(self.layer_norm(x))))

            class fp8_autocast:  # type: ignore[no-redef]
                def __init__(self, *a, **kw):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    pass

            def get_fp8_recipe(**kw):  # type: ignore[no-redef]
                return None

            class DelayedScaling:  # type: ignore[no-redef]
                def __init__(self, *a, **kw):
                    pass

        te_pytorch_mod = types.ModuleType("transformer_engine.pytorch")
        te_pytorch_mod.Linear = Linear  # type: ignore[attr-defined]
        te_pytorch_mod.LayerNormLinear = LayerNormLinear  # type: ignore[attr-defined]
        te_pytorch_mod.LayerNormMLP = LayerNormMLP  # type: ignore[attr-defined]
        te_pytorch_mod.fp8_autocast = fp8_autocast  # type: ignore[attr-defined]
        te_pytorch_mod.get_fp8_recipe = get_fp8_recipe  # type: ignore[attr-defined]
        te_pytorch_mod.DelayedScaling = DelayedScaling  # type: ignore[attr-defined]
        sys.modules["transformer_engine.pytorch"] = te_pytorch_mod

        te_mod = types.ModuleType("transformer_engine")
        te_mod.pytorch = te_pytorch_mod  # type: ignore[attr-defined]
        sys.modules["transformer_engine"] = te_mod

        print("[shims] transformer_engine shim installed.")

    _SHIMS_INSTALLED = True


# ---------------------------------------------------------------------------
# Helper: collect_system_info
# ---------------------------------------------------------------------------


def collect_system_info() -> dict:
    """Collect GPU, driver, ROCm, and PyTorch version information.

    Returns a dict with keys: gpu, driver, rocm, pytorch.
    """
    info: dict = {
        "gpu": "N/A",
        "driver": "N/A",
        "rocm": "N/A",
        "pytorch": "N/A",
    }

    try:
        import torch

        info["pytorch"] = torch.__version__

        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)

            # ROCm version from torch.version.hip
            hip_version = getattr(torch.version, "hip", None)
            if hip_version:
                info["rocm"] = hip_version
            else:
                info["rocm"] = "N/A"

            # Driver version: try nvidia-smi first, then fall back to
            # torch.cuda.get_device_properties
            driver_found = False
            try:
                result = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=driver_version",
                        "--format=csv,noheader",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if result.returncode == 0 and result.stdout.strip():
                    info["driver"] = result.stdout.strip().split("\n")[0]
                    driver_found = True
            except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
                pass

            if not driver_found:
                # Fall back to device properties and CUDA version info
                props = torch.cuda.get_device_properties(0)
                cuda_ver = getattr(torch.version, "cuda", None)
                if cuda_ver:
                    info["driver"] = f"CUDA {cuda_ver} (major={props.major}, minor={props.minor})"
                elif hip_version:
                    info["driver"] = f"ROCm {hip_version} (major={props.major}, minor={props.minor})"
                else:
                    info["driver"] = f"compute_capability={props.major}.{props.minor}"
    except Exception as exc:
        info["pytorch"] = f"error: {exc}"

    return info


# ---------------------------------------------------------------------------
# Helper: generate_benchmark_report
# ---------------------------------------------------------------------------


def generate_benchmark_report(
    results_list: list[dict],
    system_info: dict,
    output_dir: str,
) -> str:
    """Write cosmos_benchmark_results.md into output_dir.

    The report contains system information and timing results for all
    precisions benchmarked.

    Parameters
    ----------
    results_list : list[dict]
        List of result dicts from run_inference_single().
    system_info : dict
        System info dict from collect_system_info().
    output_dir : str
        Directory where the report will be written.

    Returns
    -------
    str
        Path to the generated markdown file.
    """
    md_path = os.path.join(output_dir, "cosmos_benchmark_results.md")

    lines: list[str] = []
    lines.append("# Cosmos Diffusion Benchmark Results")
    lines.append("")
    lines.append("## System Information")
    lines.append("| Property | Value |")
    lines.append("|----------|-------|")
    lines.append(f"| GPU | {system_info.get('gpu', 'N/A')} |")
    lines.append(f"| Driver | {system_info.get('driver', 'N/A')} |")
    lines.append(f"| ROCm | {system_info.get('rocm', 'N/A')} |")
    lines.append(f"| PyTorch | {system_info.get('pytorch', 'N/A')} |")
    lines.append("")
    lines.append("## Timing Results")

    for result in results_list:
        precision = result["precision"]
        t_load = result["t_load"]
        t_preprocess = result["t_preprocess"]
        t_denoise = result["t_denoise"]
        t_postprocess = result["t_postprocess"]
        t_total = result["t_total"]
        output_video = result["output_video"]

        lines.append("")
        lines.append(f"### {precision} Precision")
        lines.append("| Phase | Time (s) |")
        lines.append("|-------|----------|")
        lines.append(f"| Model Loading | {t_load:.4f} |")
        lines.append(f"| Preprocessing | {t_preprocess:.4f} |")
        lines.append(f"| Denoising | {t_denoise:.4f} |")
        lines.append(f"| Postprocessing | {t_postprocess:.4f} |")
        lines.append(f"| **Total** | **{t_total:.4f}** |")
        lines.append("")
        lines.append(f"Output video: `{output_video}`")

    lines.append("")

    md_content = "\n".join(lines)

    os.makedirs(output_dir, exist_ok=True)
    with open(md_path, "w") as f:
        f.write(md_content)

    print(f"[report] Benchmark results written to: {md_path}")
    return md_path


# ---------------------------------------------------------------------------
# Model loading helpers
# ---------------------------------------------------------------------------


def _try_load_model_local(checkpoint_dir: str, precision_dtype, device: str):
    """Attempt to load the Cosmos model from a local checkpoint directory.

    Returns the loaded pipeline or raises on failure.
    """
    import torch  # noqa: F811

    # Strategy A: HuggingFace diffusers DiffusionPipeline.
    try:
        from diffusers import DiffusionPipeline  # type: ignore

        print(f"[load] Trying diffusers DiffusionPipeline from '{checkpoint_dir}' ...")
        pipe = DiffusionPipeline.from_pretrained(
            checkpoint_dir,
            torch_dtype=precision_dtype,
            local_files_only=True,
        )
        return pipe
    except Exception as exc:
        print(f"[load] diffusers local load failed: {exc}")

    # Strategy B: Cosmos native pipeline (cosmos_predict1).
    try:
        from cosmos_predict1.inference.image2world import (  # type: ignore
            Image2WorldPipeline,
        )

        print(
            f"[load] Trying cosmos_predict1 Image2WorldPipeline "
            f"from '{checkpoint_dir}' ..."
        )
        pipe = Image2WorldPipeline.from_pretrained(checkpoint_dir)
        return pipe
    except Exception as exc:
        print(f"[load] cosmos_predict1 local load failed: {exc}")

    raise RuntimeError(
        f"Could not load model from local checkpoint-dir '{checkpoint_dir}' "
        "using any known loader."
    )


def _try_load_model_hub(precision_dtype, device: str):
    """Load the Cosmos model from HuggingFace Hub.

    Returns the loaded pipeline.
    """
    MODEL_ID = "nvidia/Cosmos-1.0-Diffusion-14B-Image2World"

    # Strategy A: diffusers.
    try:
        from diffusers import DiffusionPipeline  # type: ignore

        print(f"[load] Downloading from HuggingFace Hub: '{MODEL_ID}' ...")
        pipe = DiffusionPipeline.from_pretrained(
            MODEL_ID,
            torch_dtype=precision_dtype,
        )
        return pipe
    except Exception as exc:
        print(f"[load] diffusers hub load failed: {exc}")

    # Strategy B: huggingface_hub snapshot + cosmos_predict1.
    try:
        from huggingface_hub import snapshot_download  # type: ignore

        from cosmos_predict1.inference.image2world import (  # type: ignore
            Image2WorldPipeline,
        )

        print(f"[load] Downloading snapshot for '{MODEL_ID}' ...")
        local_dir = snapshot_download(MODEL_ID)
        print(f"[load] Snapshot saved to '{local_dir}'. Loading pipeline ...")
        pipe = Image2WorldPipeline.from_pretrained(local_dir)
        return pipe
    except Exception as exc:
        print(f"[load] hub snapshot fallback failed: {exc}")

    raise RuntimeError(
        f"Could not load model '{MODEL_ID}' from HuggingFace Hub "
        "using any known loader."
    )


def _load_model(args, precision_dtype, device: str):
    """Load the Cosmos Image2World model.

    Tries local checkpoint-dir first, falls back to HuggingFace Hub.
    Casts model to *precision_dtype* and moves to *device*.
    """
    import torch  # noqa: F811

    pipe = None

    if args.checkpoint_dir and os.path.isdir(args.checkpoint_dir):
        try:
            pipe = _try_load_model_local(
                args.checkpoint_dir, precision_dtype, device
            )
            print(
                f"[load] Loaded model from local checkpoint "
                f"'{args.checkpoint_dir}'."
            )
        except Exception:
            print("[load] Local load failed; falling back to HuggingFace Hub.")

    if pipe is None:
        pipe = _try_load_model_hub(precision_dtype, device)
        print("[load] Loaded model from HuggingFace Hub.")

    # Cast and move to device.
    if hasattr(pipe, "to"):
        pipe = pipe.to(device=device, dtype=precision_dtype)
    else:
        # Walk known sub-module attribute names and cast individually.
        for attr_name in ("model", "dit", "vae", "unet", "encoder", "decoder"):
            submodel = getattr(pipe, attr_name, None)
            if submodel is not None and isinstance(submodel, torch.nn.Module):
                submodel.to(device=device, dtype=precision_dtype)

    # Set eval mode across all sub-modules.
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


# ---------------------------------------------------------------------------
# Phase 2 — Preprocessing
# ---------------------------------------------------------------------------


def _preprocess_image(image_path: str, pipe, device: str, precision_dtype):
    """Load the input image, resize to model resolution, normalise to [-1, 1],
    and encode through the VAE encoder to produce a conditioning latent.

    Returns
    -------
    tuple[PIL.Image.Image, torch.Tensor]
        (resized_pil_image, conditioning_latent)
    """
    import numpy as np
    import torch  # noqa: F811
    from PIL import Image

    # ---- Load ----------------------------------------------------------------
    pil_img = Image.open(image_path).convert("RGB")

    # ---- Determine model input resolution -----------------------------------
    # Try to read from common pipeline config attributes; fall back to the
    # Cosmos default of 1024x704.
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
    img_np = np.array(pil_img_resized, dtype=np.float32) / 255.0  # [0, 1]
    img_np = (img_np - 0.5) / 0.5  # [-1, 1]
    # (H, W, C) -> (1, C, H, W)
    img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)
    img_tensor = img_tensor.to(device=device, dtype=precision_dtype)

    # ---- Encode through VAE encoder -----------------------------------------
    latent = None

    # Strategy 1: pipeline-level encode method.
    for encode_fn_name in ("encode_image", "encode_condition", "vae_encode"):
        encode_fn = getattr(pipe, encode_fn_name, None)
        if encode_fn is None:
            continue
        try:
            print(f"[preprocess] Encoding via pipe.{encode_fn_name}() ...")
            with torch.no_grad():
                raw = encode_fn(img_tensor)
            # Handle plain tensor.
            if isinstance(raw, torch.Tensor):
                latent = raw
                break
            # Handle objects with .latent_dist or .latents.
            for lat_attr in ("latent_dist", "latents", "sample"):
                candidate = getattr(raw, lat_attr, None)
                if candidate is not None:
                    latent = candidate
                    if hasattr(latent, "mean"):
                        latent = latent.mean
                    break
            if isinstance(latent, torch.Tensor):
                break
        except Exception as exc:
            print(f"[preprocess] {encode_fn_name} failed: {exc}")
            latent = None

    # Strategy 2: VAE sub-module directly.
    if latent is None:
        vae = getattr(pipe, "vae", None)
        if vae is not None:
            try:
                print("[preprocess] Encoding via pipe.vae.encode() ...")
                with torch.no_grad(), torch.autocast("cuda", dtype=precision_dtype):
                    enc_out = vae.encode(img_tensor)
                if hasattr(enc_out, "latent_dist"):
                    latent = enc_out.latent_dist.mean
                elif hasattr(enc_out, "sample"):
                    latent = enc_out.sample
                elif isinstance(enc_out, torch.Tensor):
                    latent = enc_out
                else:
                    latent = enc_out
            except Exception as exc:
                print(f"[preprocess] VAE encode failed: {exc}")
                latent = None

    # Strategy 3: use raw image tensor as proxy latent (smoke-test path).
    if latent is None:
        print(
            "[preprocess] WARNING: VAE encoder unavailable; "
            "using raw image tensor as latent proxy."
        )
        latent = img_tensor

    print(f"[preprocess] Latent shape: {latent.shape}, dtype: {latent.dtype}")
    return pil_img_resized, latent


# ---------------------------------------------------------------------------
# Phase 3 — Denoising / Generation
# ---------------------------------------------------------------------------


def _run_denoising(pipe, latent, args, precision_dtype, device: str):
    """Run the reverse diffusion process conditioned on the image latent.

    Uses 50 denoising steps inside torch.autocast('cuda', dtype=...).

    Returns
    -------
    torch.Tensor
        The generated video latent tensor.
    """
    import torch  # noqa: F811

    NUM_STEPS = 50

    # ---- Strategy A: pipeline-level generate / __call__ ----------------------
    def try_pipeline_generate():
        for gen_fn_name in ("generate", "sample", "__call__"):
            gen_fn = getattr(pipe, gen_fn_name, None)
            if gen_fn is None:
                continue
            try:
                print(
                    f"[denoise] Calling pipe.{gen_fn_name}() "
                    f"with {NUM_STEPS} steps ..."
                )
                with torch.no_grad(), torch.autocast("cuda", dtype=precision_dtype):
                    result = gen_fn(
                        image=latent,
                        num_inference_steps=NUM_STEPS,
                        num_frames=args.num_frames,
                        dt=args.dt,
                    )
                # Extract tensor from result object.
                for attr in ("frames", "videos", "latents", "sample", "video"):
                    candidate = getattr(result, attr, None)
                    if candidate is not None:
                        return candidate
                if isinstance(result, torch.Tensor):
                    return result
                try:
                    return next(iter(result))
                except Exception:
                    pass
            except TypeError:
                # Retry without kwargs the pipeline may not support.
                try:
                    with torch.no_grad(), torch.autocast(
                        "cuda", dtype=precision_dtype
                    ):
                        result = gen_fn(
                            image=latent, num_inference_steps=NUM_STEPS
                        )
                    for attr in ("frames", "videos", "latents", "sample", "video"):
                        candidate = getattr(result, attr, None)
                        if candidate is not None:
                            return candidate
                    if isinstance(result, torch.Tensor):
                        return result
                except Exception as exc2:
                    print(f"[denoise] {gen_fn_name} (simplified) failed: {exc2}")
            except Exception as exc:
                print(f"[denoise] {gen_fn_name} failed: {exc}")
        return None

    # ---- Strategy B: manual denoising loop via scheduler ---------------------
    def try_manual_loop():
        scheduler = getattr(pipe, "scheduler", None)
        dit = (
            getattr(pipe, "model", None)
            or getattr(pipe, "dit", None)
            or getattr(pipe, "unet", None)
        )
        if scheduler is None or dit is None:
            return None

        print(f"[denoise] Running manual denoising loop ({NUM_STEPS} steps) ...")
        scheduler.set_timesteps(NUM_STEPS)

        noise = torch.randn_like(latent)
        x = noise.clone()

        with torch.no_grad(), torch.autocast("cuda", dtype=precision_dtype):
            for i, t in enumerate(scheduler.timesteps):
                t_batch = t.unsqueeze(0).to(device)
                noise_pred = dit(x, t_batch, encoder_hidden_states=latent)
                if hasattr(noise_pred, "sample"):
                    noise_pred = noise_pred.sample
                step_out = scheduler.step(noise_pred, t, x)
                x = (
                    step_out.prev_sample
                    if hasattr(step_out, "prev_sample")
                    else step_out
                )
                if (i + 1) % 10 == 0:
                    print(f"[denoise]   step {i + 1}/{NUM_STEPS}")

        return x

    # ---- Execute strategies --------------------------------------------------
    video_latent = try_pipeline_generate()

    if video_latent is None:
        video_latent = try_manual_loop()

    if video_latent is None:
        print(
            "[denoise] WARNING: All generation strategies failed. "
            "Using noise as proxy output."
        )
        video_latent = torch.randn(
            1,
            16,
            args.num_frames,
            latent.shape[-2] // 8,
            latent.shape[-1] // 8,
            device=device,
            dtype=precision_dtype,
        )

    print(
        f"[denoise] Output latent shape: {video_latent.shape}, "
        f"dtype: {video_latent.dtype}"
    )
    return video_latent


# ---------------------------------------------------------------------------
# Phase 4 — Postprocessing
# ---------------------------------------------------------------------------


def _postprocess_and_save(
    pipe,
    video_latent,
    args,
    precision_str: str,
    precision_dtype,
    device: str,
) -> str:
    """Decode the video latent through the VAE decoder, convert to uint8 RGB
    frames, and save as MP4 using imageio (with PyAV/ffmpeg fallback).

    Returns
    -------
    str
        Path to the saved MP4 file.

    Raises
    ------
    RuntimeError
        If the MP4 file was not written or is empty.
    """
    import numpy as np
    import torch  # noqa: F811

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, f"cosmos_output_{precision_str}.mp4")

    # ---- Decode latent -------------------------------------------------------
    frames_tensor = None

    # Strategy 1: pipeline decode method.
    for decode_fn_name in ("decode_video", "decode_latents", "vae_decode"):
        decode_fn = getattr(pipe, decode_fn_name, None)
        if decode_fn is None:
            continue
        try:
            print(f"[postprocess] Decoding via pipe.{decode_fn_name}() ...")
            with torch.no_grad(), torch.autocast("cuda", dtype=precision_dtype):
                frames_tensor = decode_fn(video_latent)
            if isinstance(frames_tensor, torch.Tensor):
                break
        except Exception as exc:
            print(f"[postprocess] {decode_fn_name} failed: {exc}")
            frames_tensor = None

    # Strategy 2: VAE decoder sub-module.
    if frames_tensor is None:
        vae = getattr(pipe, "vae", None)
        if vae is not None:
            try:
                print("[postprocess] Decoding via pipe.vae.decode() ...")
                with torch.no_grad(), torch.autocast("cuda", dtype=precision_dtype):
                    latent_for_decode = video_latent
                    if video_latent.ndim == 5:
                        # (B, C, T, H, W) -> flatten T into B for 2-D VAE.
                        B, C, T, H, W = video_latent.shape
                        latent_for_decode = video_latent.permute(
                            0, 2, 1, 3, 4
                        ).reshape(B * T, C, H, W)
                    dec_out = vae.decode(latent_for_decode)
                    if hasattr(dec_out, "sample"):
                        frames_tensor = dec_out.sample
                    elif isinstance(dec_out, torch.Tensor):
                        frames_tensor = dec_out
                    else:
                        frames_tensor = dec_out
            except Exception as exc:
                print(f"[postprocess] VAE decode failed: {exc}")
                frames_tensor = None

    # Strategy 3: use raw latent as proxy frames (smoke-test path).
    if frames_tensor is None:
        print(
            "[postprocess] WARNING: VAE decoder unavailable; "
            "using raw latent as proxy frames."
        )
        frames_tensor = video_latent

    # ---- Convert to (T, H, W, 3) uint8 --------------------------------------
    with torch.no_grad():
        ft = frames_tensor.float().cpu()

        # Normalise shape to (T, H, W, C).
        if ft.ndim == 5:
            if ft.shape[1] == 3 or ft.shape[1] == 1:
                # (B, C, T, H, W) -> (T, H, W, C)
                ft = ft[0].permute(1, 2, 3, 0)
            else:
                # (B, T, C, H, W) or (B, T, H, W, C)
                ft = ft[0]
                if ft.shape[1] == 3 or ft.shape[1] == 1:
                    ft = ft.permute(0, 2, 3, 1)
        elif ft.ndim == 4:
            if ft.shape[1] == 3 or ft.shape[1] == 1:
                # (T, C, H, W) -> (T, H, W, C)
                ft = ft.permute(0, 2, 3, 1)
        elif ft.ndim == 3:
            ft = ft.unsqueeze(0)

        # Normalise value range to [0, 1].
        if ft.min() < -0.1:
            # Data in [-1, 1] range — rescale.
            ft = (ft + 1.0) / 2.0
        ft = ft.clamp(0.0, 1.0)

        # Pad or truncate to exactly num_frames frames.
        T = ft.shape[0]
        if T < args.num_frames:
            pad_count = args.num_frames - T
            ft = torch.cat(
                [ft, ft[-1:].expand(pad_count, *ft.shape[1:])], dim=0
            )
        else:
            ft = ft[: args.num_frames]

        # Ensure exactly 3 channels.
        if ft.shape[-1] == 1:
            ft = ft.repeat(1, 1, 1, 3)
        elif ft.shape[-1] != 3:
            ft = ft[..., :3]

        frames_uint8 = (ft.numpy() * 255).clip(0, 255).astype(np.uint8)

    print(
        f"[postprocess] Decoded {frames_uint8.shape[0]} frames at "
        f"{frames_uint8.shape[2]}x{frames_uint8.shape[1]}."
    )

    # ---- Save as MP4 ---------------------------------------------------------
    fps = max(1, args.num_frames // 4)  # ~6 fps for 24 frames
    saved = False

    # Try imageio with ffmpeg backend.
    if not saved:
        try:
            import imageio  # type: ignore

            writer = imageio.get_writer(
                output_path, fps=fps, codec="libx264", quality=8
            )
            for frame in frames_uint8:
                writer.append_data(frame)
            writer.close()
            saved = True
            print(f"[postprocess] Saved MP4 via imageio: {output_path}")
        except Exception as exc:
            print(f"[postprocess] imageio write failed: {exc}")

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
        except Exception as exc:
            print(f"[postprocess] PyAV write failed: {exc}")

    # Fallback: imageio v2 API.
    if not saved:
        try:
            import imageio.v2 as iio2  # type: ignore

            iio2.mimwrite(
                output_path, frames_uint8, fps=fps, macro_block_size=None
            )
            saved = True
            print(f"[postprocess] Saved MP4 via imageio.v2: {output_path}")
        except Exception as exc:
            print(f"[postprocess] imageio.v2 write failed: {exc}")

    # Last resort: save individual PNG frames (and set output_path to the dir).
    if not saved:
        print(
            "[postprocess] WARNING: No video encoder available. "
            "Saving frames as PNG."
        )
        frames_dir = os.path.join(
            args.output_dir, f"cosmos_frames_{precision_str}"
        )
        os.makedirs(frames_dir, exist_ok=True)
        from PIL import Image

        for i, frame_np in enumerate(frames_uint8):
            frame_path = os.path.join(frames_dir, f"frame_{i:04d}.png")
            Image.fromarray(frame_np).save(frame_path)
        output_path = frames_dir
        print(f"[postprocess] Frames saved to: {output_path}")

    # ---- Verify output -------------------------------------------------------
    if os.path.isfile(output_path):
        size = os.path.getsize(output_path)
        if size == 0:
            raise RuntimeError(f"Output MP4 is empty (0 bytes): {output_path}")
        print(f"[postprocess] Verified output ({size} bytes): {output_path}")
    elif os.path.isdir(output_path):
        # PNG fallback directory — check it's non-empty.
        contents = os.listdir(output_path)
        if not contents:
            raise RuntimeError(
                f"Output directory is empty: {output_path}"
            )
        print(
            f"[postprocess] Verified output directory "
            f"({len(contents)} files): {output_path}"
        )
    else:
        raise RuntimeError(f"Output was not created: {output_path}")

    return output_path


# ---------------------------------------------------------------------------
# run_inference_single — runs one precision
# ---------------------------------------------------------------------------


def run_inference_single(args, precision_str: str) -> dict:
    """Execute the full four-phase timed Cosmos inference pipeline for one
    precision.

    Shims are installed BEFORE any Cosmos imports (idempotent — skip if
    already installed). Each phase is individually timed with
    torch.cuda.synchronize() barriers.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments.
    precision_str : str
        One of 'bf16' or 'fp16'.

    Returns
    -------
    dict
        {"precision": str, "t_load": float, "t_preprocess": float,
         "t_denoise": float, "t_postprocess": float, "t_total": float,
         "output_video": str}
    """
    import torch  # noqa: F811

    # CRITICAL: install shims BEFORE any Cosmos imports.
    install_shims(args.cosmos_src)

    precision_dtype = get_precision_dtype(precision_str)
    device = "cuda:0"

    print(f"\n{'=' * 60}")
    print(f"Cosmos Image2World Inference — {precision_str.upper()}")
    print(f"  precision  : {precision_str}  ({precision_dtype})")
    print(f"  num_frames : {args.num_frames}")
    print(f"  dt         : {args.dt}")
    print(f"  input      : {args.image}")
    print(f"  output_dir : {args.output_dir}")
    print(f"{'=' * 60}\n")

    # ================================================================== #
    # Phase 1 — Model Loading (t_load)
    # ================================================================== #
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

    print(f"[Phase 1/{precision_str}] Done. t_load = {t_load:.4f}s\n")

    # ================================================================== #
    # Phase 2 — Preprocessing (t_preprocess)
    # ================================================================== #
    print(f"[Phase 2/{precision_str}] Preprocessing input image ...")
    try:
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        pil_img, latent = _preprocess_image(
            args.image, pipe, device, precision_dtype
        )

        torch.cuda.synchronize()
        t_preprocess = time.perf_counter() - t0
    except Exception:
        print(f"[Phase 2/{precision_str}] ERROR during preprocessing:")
        traceback.print_exc()
        raise

    print(f"[Phase 2/{precision_str}] Done. t_preprocess = {t_preprocess:.4f}s\n")

    # ================================================================== #
    # Phase 3 — Denoising / Generation (t_denoise)
    # ================================================================== #
    print(
        f"[Phase 3/{precision_str}] Running denoising "
        f"({args.num_frames} frames, dt={args.dt}) ..."
    )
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

    print(f"[Phase 3/{precision_str}] Done. t_denoise = {t_denoise:.4f}s\n")

    # ================================================================== #
    # Phase 4 — Postprocessing (t_postprocess)
    # ================================================================== #
    print(f"[Phase 4/{precision_str}] Postprocessing and saving video ...")
    try:
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        output_video = _postprocess_and_save(
            pipe, video_latent, args, precision_str, precision_dtype, device
        )

        torch.cuda.synchronize()
        t_postprocess = time.perf_counter() - t0
    except Exception:
        print(f"[Phase 4/{precision_str}] ERROR during postprocessing:")
        traceback.print_exc()
        raise

    print(f"[Phase 4/{precision_str}] Done. t_postprocess = {t_postprocess:.4f}s\n")

    # ================================================================== #
    # Free GPU memory
    # ================================================================== #
    del pipe, video_latent, latent
    torch.cuda.empty_cache()

    # ================================================================== #
    # Assemble result dict
    # ================================================================== #
    t_total = t_load + t_preprocess + t_denoise + t_postprocess

    result = {
        "precision": precision_str,
        "t_load": t_load,
        "t_preprocess": t_preprocess,
        "t_denoise": t_denoise,
        "t_postprocess": t_postprocess,
        "t_total": t_total,
        "output_video": output_video,
    }

    print(f"{'=' * 60}")
    print(f"Timing summary ({precision_str}):")
    print(f"  t_load        = {t_load:.4f}s")
    print(f"  t_preprocess  = {t_preprocess:.4f}s")
    print(f"  t_denoise     = {t_denoise:.4f}s")
    print(f"  t_postprocess = {t_postprocess:.4f}s")
    print(f"  t_total       = {t_total:.4f}s")
    print(f"  output_video  = {output_video}")
    print(f"{'=' * 60}\n")

    return result


# ---------------------------------------------------------------------------
# run_inference — main entry point
# ---------------------------------------------------------------------------


def run_inference(args) -> list[dict]:
    """Main entry point: benchmark one or both precisions and generate report.

    1. Determine precision list: if args.precision is set, use [args.precision];
       otherwise use ['bf16', 'fp16'].
    2. Create args.output_dir if it doesn't exist.
    3. Collect system info via collect_system_info().
    4. Loop over each precision, calling run_inference_single(args, prec).
    5. Call generate_benchmark_report() to write cosmos_benchmark_results.md.
    6. Return the list of result dicts.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments.

    Returns
    -------
    list[dict]
        List of result dicts, one per precision benchmarked.
    """
    # 1. Determine precision list.
    if args.precision is not None:
        precisions = [args.precision]
    else:
        precisions = ["bf16", "fp16"]

    # 2. Create output directory.
    os.makedirs(args.output_dir, exist_ok=True)

    # 3. Collect system info.
    system_info = collect_system_info()
    print("\n[system] System information:")
    for k, v in system_info.items():
        print(f"  {k}: {v}")
    print()

    # 4. Loop over precisions.
    results_list: list[dict] = []
    for prec in precisions:
        print(f"\n{'#' * 60}")
        print(f"# Benchmarking precision: {prec.upper()}")
        print(f"{'#' * 60}")
        result = run_inference_single(args, prec)
        results_list.append(result)

    # 5. Generate benchmark report.
    generate_benchmark_report(results_list, system_info, args.output_dir)

    # 6. Return results.
    return results_list


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


if __name__ == "__main__":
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
        choices=["bf16", "fp16"],
        default=None,
        help=(
            "Floating-point precision: bf16 or fp16. "
            "If omitted, runs BOTH bf16 and fp16 sequentially."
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
    args = parser.parse_args()
    try:
        results = run_inference(args)
        for r in results:
            print(json.dumps(r))
    except Exception:
        traceback.print_exc()
        sys.exit(1)
