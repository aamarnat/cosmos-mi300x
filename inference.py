"""
inference.py — Cosmos-2.5-Predict-14B Video-to-World inference & benchmark script.

Runs the pipeline in FP16 and BF16, times each phase (model load, preprocessing,
denoising/generation, postprocessing), saves output MP4s, and writes a Markdown
benchmark report.
"""

import os
import sys
import time
import subprocess
import pathlib

import torch
import imageio
from PIL import Image

# ---------------------------------------------------------------------------
# Optional HF Hub import (used for token fallback only)
# ---------------------------------------------------------------------------
try:
    import huggingface_hub
    _HF_HUB_AVAILABLE = True
except ImportError:
    _HF_HUB_AVAILABLE = False

from diffusers import CosmosVideoToWorldPipeline

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
NUM_FRAMES = 25
NUM_INFERENCE_STEPS = 50
FPS = 5
INPUT_IMAGE = "/workspace/output/input_image.png"
OUTPUT_DIR = pathlib.Path("/workspace/output")
MODEL_ID = "nvidia/Cosmos-2.5-Predict-14B"

# ---------------------------------------------------------------------------
# HF_TOKEN validation
# ---------------------------------------------------------------------------

def validate_hf_token() -> str:
    """
    Return a valid Hugging Face token or exit with a clear error message.

    Checks (in order):
      1. HF_TOKEN environment variable
      2. huggingface_hub.HfFolder.get_token() (set by `huggingface-cli login`)
    """
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        print(f"[auth] HF_TOKEN found in environment (length={len(token)}).")
        return token

    if _HF_HUB_AVAILABLE:
        token = huggingface_hub.HfFolder.get_token() or ""
        if token.strip():
            print("[auth] HF token found via huggingface_hub cache.")
            return token.strip()

    print(
        "\n[ERROR] No Hugging Face token found.\n"
        "\n"
        "  nvidia/Cosmos-2.5-Predict-14B is a *gated* model that requires you to:\n"
        "    1. Accept the model licence at https://huggingface.co/nvidia/Cosmos-2.5-Predict-14B\n"
        "    2. Provide a valid token via ONE of these methods:\n"
        "         a) Environment variable:  export HF_TOKEN=hf_...\n"
        "         b) CLI login (persists):  huggingface-cli login\n"
        "\n"
        "  Re-run this script after completing the steps above.\n"
    )
    sys.exit(1)


# ---------------------------------------------------------------------------
# System information
# ---------------------------------------------------------------------------

def _run(cmd: list[str]) -> str:
    """Run a subprocess command and return stripped stdout, or '' on error."""
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        return result.stdout.strip()
    except Exception:
        return ""


def collect_system_info() -> dict:
    """
    Collect GPU / ROCm / PyTorch version information.

    Returns
    -------
    dict with keys:
        gpu_info       – rocm-smi --showproductname output
        rocm_version   – content of /opt/rocm/.info/version
        torch_version  – torch.__version__
        hip_version    – torch.version.hip (or 'N/A')
        cuda_available – whether torch.cuda.is_available()
        device_name    – torch.cuda.get_device_name(0) if available
        device_count   – number of CUDA/ROCm devices
    """
    gpu_info = _run(["rocm-smi", "--showproductname"])
    rocm_version = _run(["cat", "/opt/rocm/.info/version"])

    hip_version = getattr(torch.version, "hip", None) or "N/A"
    cuda_available = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_available else "N/A"
    device_count = torch.cuda.device_count() if cuda_available else 0

    info = {
        "gpu_info": gpu_info or "N/A",
        "rocm_version": rocm_version or "N/A",
        "torch_version": torch.__version__,
        "hip_version": hip_version,
        "cuda_available": cuda_available,
        "device_name": device_name,
        "device_count": device_count,
    }

    print("\n[system] System information:")
    for k, v in info.items():
        print(f"  {k}: {v}")
    print()

    return info


# ---------------------------------------------------------------------------
# Timing helper
# ---------------------------------------------------------------------------

class PhaseTimer:
    """
    Context manager that records both wall-clock time and GPU (HIP/CUDA) time
    for a single pipeline phase.

    Usage
    -----
    with PhaseTimer("Model Loading") as t:
        ... # work here
    print(t.wall_seconds, t.gpu_ms)
    """

    def __init__(self, phase_name: str, device: str = "cuda"):
        self.phase_name = phase_name
        self.device = device
        self.wall_seconds: float = 0.0
        self.gpu_ms: float = 0.0

    def __enter__(self):
        # GPU events (works on ROCm/HIP because ROCm exposes as cuda)
        self._start_event = torch.cuda.Event(enable_timing=True)
        self._end_event = torch.cuda.Event(enable_timing=True)
        self._start_event.record()
        # Wall clock
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Wall clock stop
        self.wall_seconds = time.perf_counter() - self._t0

        # GPU stop & sync
        self._end_event.record()
        torch.cuda.synchronize()
        self.gpu_ms = self._start_event.elapsed_time(self._end_event)

        print(
            f"  [{self.phase_name}] wall={self.wall_seconds:.3f}s  "
            f"gpu={self.gpu_ms:.1f}ms"
        )
        # Do not suppress exceptions
        return False


# ---------------------------------------------------------------------------
# Core pipeline functions
# ---------------------------------------------------------------------------

def load_model(model_id: str, torch_dtype: torch.dtype, token: str):
    """
    Load CosmosVideoToWorldPipeline from HuggingFace Hub and move to CUDA.

    Parameters
    ----------
    model_id    : HF repo id, e.g. 'nvidia/Cosmos-2.5-Predict-14B'
    torch_dtype : torch.float16 or torch.bfloat16
    token       : valid HF auth token (gated model)

    Returns
    -------
    (pipeline, timing_dict)
    """
    dtype_name = "FP16" if torch_dtype == torch.float16 else "BF16"
    print(f"\n[load_model] Loading {model_id} in {dtype_name} …")

    with PhaseTimer("Model Loading") as timer:
        try:
            pipe = CosmosVideoToWorldPipeline.from_pretrained(
                model_id,
                torch_dtype=torch_dtype,
                token=token,
            )
            pipe = pipe.to("cuda")
        except OSError as exc:
            if "gated" in str(exc).lower() or "401" in str(exc) or "403" in str(exc):
                print(
                    "\n[ERROR] Access denied when downloading the model.\n"
                    "  Make sure you have accepted the licence at:\n"
                    "    https://huggingface.co/nvidia/Cosmos-2.5-Predict-14B\n"
                    "  and that your HF_TOKEN has read permissions.\n"
                )
                sys.exit(1)
            raise
        except Exception as exc:
            print(f"\n[ERROR] Unexpected error loading model: {exc}")
            raise

    return pipe, {"wall": timer.wall_seconds, "gpu_ms": timer.gpu_ms}


def preprocess_image(image_path: str):
    """
    Load and preprocess the conditioning image for the pipeline.

    The Cosmos pipeline accepts a PIL Image directly; resizing is done here
    to a safe default (1280×704 16:9) if the source differs significantly.

    Returns
    -------
    (pil_image, timing_dict)
    """
    print(f"\n[preprocess] Loading image from {image_path} …")

    with PhaseTimer("Preprocessing") as timer:
        img = Image.open(image_path).convert("RGB")
        w, h = img.size
        print(f"  original size: {w}×{h}")

        # Cosmos-2.5 expects spatial dims divisible by 16; 1280×704 is a safe choice.
        target_w, target_h = 1280, 704
        if (w, h) != (target_w, target_h):
            img = img.resize((target_w, target_h), Image.LANCZOS)
            print(f"  resized to:    {target_w}×{target_h}")

    return img, {"wall": timer.wall_seconds, "gpu_ms": timer.gpu_ms}


def run_inference(pipe, image, num_frames: int, num_inference_steps: int):
    """
    Run the Cosmos video-to-world pipeline.

    Returns
    -------
    (output, timing_dict)
    """
    print(
        f"\n[inference] Running pipeline  "
        f"num_frames={num_frames}  num_inference_steps={num_inference_steps} …"
    )

    with PhaseTimer("Denoising/Generation") as timer:
        output = pipe(
            image,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
        )

    return output, {"wall": timer.wall_seconds, "gpu_ms": timer.gpu_ms}


def postprocess_and_save(output, output_path: pathlib.Path, fps: int):
    """
    Extract frames from pipeline output, convert to uint8, and write an MP4.

    The diffusers VideoToWorld pipeline returns an object whose .frames
    attribute is a list of lists of PIL Images (one list per batch item).

    Returns
    -------
    timing_dict
    """
    print(f"\n[postprocess] Saving video to {output_path} …")

    with PhaseTimer("Postprocessing") as timer:
        # output.frames is List[List[PIL.Image]] — take first batch item
        raw_frames = output.frames[0]
        frames_np = []
        for frame in raw_frames:
            if isinstance(frame, Image.Image):
                frames_np.append(
                    # Ensure uint8 RGB
                    frame.convert("RGB")
                    .__array__()
                    .astype("uint8")
                    if hasattr(frame, "__array__")
                    else __import__("numpy").array(frame.convert("RGB"), dtype="uint8")
                )
            else:
                # Already a numpy array or tensor
                import numpy as np
                arr = frame
                if hasattr(arr, "numpy"):
                    arr = arr.cpu().numpy()
                if arr.dtype != "uint8":
                    arr = (arr * 255).clip(0, 255).astype("uint8")
                frames_np.append(arr)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimwrite(
            str(output_path),
            frames_np,
            fps=fps,
            codec="libx264",
        )
        print(f"  Wrote {len(frames_np)} frames → {output_path}")

    return {"wall": timer.wall_seconds, "gpu_ms": timer.gpu_ms}


# ---------------------------------------------------------------------------
# Benchmark orchestrator
# ---------------------------------------------------------------------------

def run_benchmark(
    precision_name: str,
    torch_dtype: torch.dtype,
    input_image_path: str,
    output_video_path: pathlib.Path,
    token: str,
) -> dict:
    """
    Run the full inference pipeline for one precision mode and return timing.

    Parameters
    ----------
    precision_name    : 'FP16' or 'BF16'
    torch_dtype       : torch.float16 or torch.bfloat16
    input_image_path  : path to conditioning PNG
    output_video_path : where to write the MP4
    token             : HF auth token

    Returns
    -------
    dict with keys:
        model_load_wall, model_load_gpu,
        preprocess_wall, preprocess_gpu,
        denoise_wall,    denoise_gpu,
        postprocess_wall, postprocess_gpu,
        total_wall
    """
    print(f"\n{'='*60}")
    print(f"  BENCHMARK: {precision_name}")
    print(f"{'='*60}")

    t_total_start = time.perf_counter()

    # 1. Load model
    pipe, load_t = load_model(MODEL_ID, torch_dtype, token)

    # 2. Preprocess image
    image, pre_t = preprocess_image(input_image_path)

    # 3. Run inference
    output, denoise_t = run_inference(pipe, image, NUM_FRAMES, NUM_INFERENCE_STEPS)

    # 4. Save output
    post_t = postprocess_and_save(output, output_video_path, FPS)

    total_wall = time.perf_counter() - t_total_start

    # Explicitly release pipeline to free GPU memory
    del pipe
    del output
    torch.cuda.empty_cache()

    results = {
        "model_load_wall": load_t["wall"],
        "model_load_gpu":  load_t["gpu_ms"],
        "preprocess_wall": pre_t["wall"],
        "preprocess_gpu":  pre_t["gpu_ms"],
        "denoise_wall":    denoise_t["wall"],
        "denoise_gpu":     denoise_t["gpu_ms"],
        "postprocess_wall": post_t["wall"],
        "postprocess_gpu":  post_t["gpu_ms"],
        "total_wall":      total_wall,
    }

    print(f"\n  [{precision_name} TOTAL] wall={total_wall:.3f}s")
    return results


# ---------------------------------------------------------------------------
# Markdown report generator
# ---------------------------------------------------------------------------

def _fmt_s(seconds: float) -> str:
    return f"{seconds:.3f} s"


def _fmt_ms(ms: float) -> str:
    return f"{ms:.1f} ms"


def generate_report(
    system_info: dict,
    fp16_results: dict,
    bf16_results: dict,
    output_path: pathlib.Path,
) -> None:
    """
    Write a Markdown benchmark report with 6 sections.

    Parameters
    ----------
    system_info  : from collect_system_info()
    fp16_results : from run_benchmark('FP16', …)
    bf16_results : from run_benchmark('BF16', …)
    output_path  : Path to write the .md file
    """

    # ---- Section 4 calculations ----
    fp16_total = fp16_results["total_wall"]
    bf16_total = bf16_results["total_wall"]

    if fp16_total < bf16_total:
        faster_name = "FP16"
        slower_name = "BF16"
        pct_diff = (bf16_total - fp16_total) / bf16_total * 100
    elif bf16_total < fp16_total:
        faster_name = "BF16"
        slower_name = "FP16"
        pct_diff = (fp16_total - bf16_total) / fp16_total * 100
    else:
        faster_name = "FP16 = BF16"
        slower_name = ""
        pct_diff = 0.0

    fp16_mp4 = OUTPUT_DIR / "cosmos_output_fp16.mp4"
    bf16_mp4 = OUTPUT_DIR / "cosmos_output_bf16.mp4"

    md = f"""# Cosmos-2.5-Predict-14B Benchmark Results

Generated: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}

---

## Section 1: System Information

| Field             | Value |
|-------------------|-------|
| GPU Model         | `{system_info['device_name']}` |
| Device Count      | {system_info['device_count']} |
| ROCm Version      | `{system_info['rocm_version']}` |
| PyTorch Version   | `{system_info['torch_version']}` |
| HIP Version       | `{system_info['hip_version']}` |
| CUDA Available    | {system_info['cuda_available']} |
| rocm-smi output   | |

```
{system_info['gpu_info']}
```

---

## Section 2: Timing Breakdown — FP16

| Phase                  | Wall-clock   | GPU time     |
|------------------------|--------------|--------------|
| Model Loading          | {_fmt_s(fp16_results['model_load_wall'])} | {_fmt_ms(fp16_results['model_load_gpu'])} |
| Preprocessing          | {_fmt_s(fp16_results['preprocess_wall'])} | {_fmt_ms(fp16_results['preprocess_gpu'])} |
| Denoising / Generation | {_fmt_s(fp16_results['denoise_wall'])} | {_fmt_ms(fp16_results['denoise_gpu'])} |
| Postprocessing         | {_fmt_s(fp16_results['postprocess_wall'])} | {_fmt_ms(fp16_results['postprocess_gpu'])} |
| **Total**              | **{_fmt_s(fp16_results['total_wall'])}** | — |

---

## Section 3: Timing Breakdown — BF16

| Phase                  | Wall-clock   | GPU time     |
|------------------------|--------------|--------------|
| Model Loading          | {_fmt_s(bf16_results['model_load_wall'])} | {_fmt_ms(bf16_results['model_load_gpu'])} |
| Preprocessing          | {_fmt_s(bf16_results['preprocess_wall'])} | {_fmt_ms(bf16_results['preprocess_gpu'])} |
| Denoising / Generation | {_fmt_s(bf16_results['denoise_wall'])} | {_fmt_ms(bf16_results['denoise_gpu'])} |
| Postprocessing         | {_fmt_s(bf16_results['postprocess_wall'])} | {_fmt_ms(bf16_results['postprocess_gpu'])} |
| **Total**              | **{_fmt_s(bf16_results['total_wall'])}** | — |

---

## Section 4: Precision Comparison

| Metric           | FP16          | BF16          |
|------------------|---------------|---------------|
| Total wall-clock | {_fmt_s(fp16_total)} | {_fmt_s(bf16_total)} |
| Denoising only   | {_fmt_s(fp16_results['denoise_wall'])} | {_fmt_s(bf16_results['denoise_wall'])} |

**Result:** {faster_name} is faster by {pct_diff:.1f}% (total wall-clock).

> Note: Model loading dominates total time. For a fairer comparison of compute
> throughput, focus on the **Denoising / Generation** row.

---

## Section 5: Output Files

| Precision | Output Path |
|-----------|-------------|
| FP16      | `{fp16_mp4}` |
| BF16      | `{bf16_mp4}` |

Both videos: {NUM_FRAMES} frames @ {FPS} fps ≈ {NUM_FRAMES / FPS:.1f} s playback duration.

---

## Section 6: Notes

- **MIOpen kernel tuning:** On the **first run** against new hardware, MIOpen may spend
  significant time auto-tuning convolution kernels. This inflates model-loading and the
  first denoising step. Subsequent runs (with a warm cache at `~/.config/miopen/`) will
  be faster and more representative of steady-state throughput.

- **num_frames:** `{NUM_FRAMES}` (as specified; governs temporal length of generated video)

- **num_inference_steps:** `{NUM_INFERENCE_STEPS}` (DDPM/flow-matching denoising steps;
  higher = better quality, longer runtime)

- **fps:** `{FPS}` (output video frame-rate; {NUM_FRAMES} frames / {FPS} fps = {NUM_FRAMES / FPS:.1f} s)

- The pipeline was executed **twice** (FP16 then BF16) with GPU memory cleared between
  runs (`del pipe; torch.cuda.empty_cache()`).

- No flash-attn, transformer_engine, apex, or megatron dependencies are used; the script
  relies solely on PyTorch + diffusers + imageio.
"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(md, encoding="utf-8")
    print(f"\n[report] Markdown report written to {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # ------------------------------------------------------------------
    # 1. Validate HF token
    # ------------------------------------------------------------------
    token = validate_hf_token()

    # ------------------------------------------------------------------
    # 2. Collect system info
    # ------------------------------------------------------------------
    system_info = collect_system_info()

    # Ensure output directory exists
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 3. FP16 benchmark
    # ------------------------------------------------------------------
    fp16_output = OUTPUT_DIR / "cosmos_output_fp16.mp4"
    fp16_results = run_benchmark(
        precision_name="FP16",
        torch_dtype=torch.float16,
        input_image_path=INPUT_IMAGE,
        output_video_path=fp16_output,
        token=token,
    )

    # ------------------------------------------------------------------
    # 4. Clear GPU memory between runs
    # ------------------------------------------------------------------
    print("\n[cleanup] Clearing GPU memory between FP16 and BF16 runs …")
    # The pipe object is local to run_benchmark; ask GC + CUDA cache to flush.
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    print("  GPU cache cleared.")

    # ------------------------------------------------------------------
    # 5. BF16 benchmark
    # ------------------------------------------------------------------
    bf16_output = OUTPUT_DIR / "cosmos_output_bf16.mp4"
    bf16_results = run_benchmark(
        precision_name="BF16",
        torch_dtype=torch.bfloat16,
        input_image_path=INPUT_IMAGE,
        output_video_path=bf16_output,
        token=token,
    )

    # ------------------------------------------------------------------
    # 6. Clear GPU memory
    # ------------------------------------------------------------------
    print("\n[cleanup] Final GPU memory clear …")
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 7. Generate Markdown report
    # ------------------------------------------------------------------
    report_path = OUTPUT_DIR / "cosmos_benchmark_results.md"
    generate_report(system_info, fp16_results, bf16_results, report_path)

    # ------------------------------------------------------------------
    # 8. Print summary
    # ------------------------------------------------------------------
    print(
        f"""
{'='*60}
  BENCHMARK COMPLETE
{'='*60}

  Model     : {MODEL_ID}
  Frames    : {NUM_FRAMES}  |  Steps: {NUM_INFERENCE_STEPS}  |  FPS: {FPS}

  ┌──────────────┬──────────────────┬──────────────────┐
  │ Phase        │      FP16        │      BF16        │
  ├──────────────┼──────────────────┼──────────────────┤
  │ Model Load   │ {fp16_results['model_load_wall']:>10.3f} s    │ {bf16_results['model_load_wall']:>10.3f} s    │
  │ Preprocess   │ {fp16_results['preprocess_wall']:>10.3f} s    │ {bf16_results['preprocess_wall']:>10.3f} s    │
  │ Denoising    │ {fp16_results['denoise_wall']:>10.3f} s    │ {bf16_results['denoise_wall']:>10.3f} s    │
  │ Postprocess  │ {fp16_results['postprocess_wall']:>10.3f} s    │ {bf16_results['postprocess_wall']:>10.3f} s    │
  ├──────────────┼──────────────────┼──────────────────┤
  │ TOTAL        │ {fp16_results['total_wall']:>10.3f} s    │ {bf16_results['total_wall']:>10.3f} s    │
  └──────────────┴──────────────────┴──────────────────┘

  Output videos : {fp16_output}
                  {bf16_output}
  Report        : {report_path}
"""
    )


if __name__ == "__main__":
    main()
