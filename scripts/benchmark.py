"""
scripts/benchmark.py
====================
Main entry point for the Cosmos 14B MI300X benchmark.

Orchestrates:
  1. System info collection  (GPU, ROCm, driver, PyTorch, Python)
  2. Test image generation   (synthetic 1024x1024 scene)
  3. BF16 inference run      (timed, four phases)
  4. FP16 inference run      (timed, four phases)
  5. Markdown report generation (full or partial)

Imports
-------
- ``from report_generator import generate_report, generate_partial_report``
- ``run_inference_single`` from ``run_inference`` (try/import pattern)
- ``generate_test_image`` from ``generate_test_image`` (try/import pattern)

Usage
-----
    python scripts/benchmark.py \\
        [--output-dir output/] \\
        [--report-path cosmos_benchmark_results.md] \\
        [--num-frames 24] \\
        [--dt 0.2] \\
        [--cosmos-src /workspace/Cosmos] \\
        [--checkpoint-dir /workspace/checkpoints]

Exit codes
----------
  0 -- both BF16 and FP16 runs succeeded
  1 -- one or both runs failed, or torch.cuda is unavailable
       (the report is still written before exit)

Output files produced
---------------------
- ``cosmos_benchmark_results.md``        (via report_generator)
- ``output/cosmos_output_bf16.mp4``      (produced by run_inference)
- ``output/cosmos_output_fp16.mp4``      (produced by run_inference)

Timing integrity
----------------
This script does NOT fabricate or hardcode any timing values.  All timing
data flows from ``run_inference_single()`` in ``run_inference.py``, which
uses ``torch.cuda.synchronize()`` before every ``time.perf_counter()`` call
(both start and stop of each phase).  The pattern in run_inference.py is::

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    # ... GPU work ...
    torch.cuda.synchronize()   # <-- ensures all GPU kernels have finished
    elapsed = time.perf_counter() - t0

This script validates that the returned timing dict has all required keys
(``model_loading``, ``preprocessing``, ``denoising``, ``postprocessing``,
``total``) and that every value is a positive float.  If validation fails,
the run is treated as a failure.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import traceback

# ---------------------------------------------------------------------------
# Required timing keys (must match report_generator's expectations)
# ---------------------------------------------------------------------------

_REQUIRED_TIMING_KEYS: tuple[str, ...] = (
    "model_loading",
    "preprocessing",
    "denoising",
    "postprocessing",
    "total",
)


# ---------------------------------------------------------------------------
# 1. collect_system_info
# ---------------------------------------------------------------------------


def collect_system_info() -> dict:
    """Collect GPU, ROCm, driver, PyTorch, and Python version information.

    Returns a dict with keys::

        gpu_name, gpu_memory, rocm_version, driver_version,
        pytorch_version, python_version, rocm_arch

    Never raises -- every sub-collection is wrapped in try/except so partial
    information is still returned even when some sources are unavailable.
    """
    info: dict = {
        "gpu_name": "N/A",
        "gpu_memory": "N/A",
        "rocm_version": "N/A",
        "driver_version": "N/A",
        "pytorch_version": "N/A",
        "python_version": "N/A",
        "rocm_arch": "N/A",
    }

    # ---- Python version -------------------------------------------------------
    try:
        info["python_version"] = sys.version.split()[0]
    except Exception as exc:
        info["python_version"] = f"error: {exc}"

    # ---- PyTorch version ------------------------------------------------------
    try:
        import torch

        info["pytorch_version"] = torch.__version__
    except Exception as exc:
        info["pytorch_version"] = f"error: {exc}"

    # ---- ROCm architecture (env var, defaults to gfx942) ----------------------
    try:
        info["rocm_arch"] = os.environ.get("PYTORCH_ROCM_ARCH", "gfx942")
    except Exception as exc:
        info["rocm_arch"] = f"error: {exc}"

    # ---- GPU name and memory (requires CUDA/ROCm device) ----------------------
    try:
        import torch

        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            total_mem_bytes = torch.cuda.get_device_properties(0).total_memory
            total_mem_gb = total_mem_bytes / (1024 ** 3)
            info["gpu_memory"] = f"{total_mem_gb:.0f} GB"
        else:
            info["gpu_name"] = "No CUDA device"
            info["gpu_memory"] = "N/A"
    except Exception as exc:
        info["gpu_name"] = f"error: {exc}"
        info["gpu_memory"] = "N/A"

    # ---- ROCm version ---------------------------------------------------------
    # Strategy A: read /opt/rocm/.info/version
    try:
        rocm_info_path = "/opt/rocm/.info/version"
        if os.path.isfile(rocm_info_path):
            with open(rocm_info_path, encoding="utf-8") as fh:
                info["rocm_version"] = fh.read().strip()
    except Exception:
        pass  # fall through to next strategy

    # Strategy B: parse rocminfo output if file not found / unreadable
    if info["rocm_version"] == "N/A":
        try:
            result = subprocess.run(
                ["rocminfo"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if result.returncode == 0:
                for line in result.stdout.splitlines():
                    if "ROCm" in line and "version" in line.lower():
                        info["rocm_version"] = line.strip()
                        break
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            pass  # rocminfo not available -- try next strategy
        except Exception:
            pass

    # Strategy C: fall back to torch.version.hip
    if info["rocm_version"] == "N/A":
        try:
            import torch

            hip_version = getattr(torch.version, "hip", None)
            if hip_version:
                info["rocm_version"] = hip_version
        except Exception:
            pass

    # ---- Driver version -------------------------------------------------------
    # Strategy A: rocm-smi --version
    try:
        result = subprocess.run(
            ["rocm-smi", "--version"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if result.returncode == 0 and result.stdout.strip():
            # Parse the first non-empty line from rocm-smi output
            for line in result.stdout.strip().splitlines():
                stripped = line.strip()
                if stripped:
                    info["driver_version"] = stripped
                    break
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass  # rocm-smi not available -- try next strategy
    except Exception:
        pass

    # Strategy B: nvidia-smi (CUDA environments)
    if info["driver_version"] == "N/A":
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=driver_version",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if result.returncode == 0 and result.stdout.strip():
                info["driver_version"] = result.stdout.strip().splitlines()[0]
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            pass
        except Exception:
            pass

    return info


# ---------------------------------------------------------------------------
# 2. Timing validation
# ---------------------------------------------------------------------------


def _validate_timings(timings: object, precision_label: str) -> list[str]:
    """Validate that *timings* contains all required keys with positive floats.

    Parameters
    ----------
    timings
        The object returned by ``run_inference`` -- expected to be a dict with
        keys ``model_loading``, ``preprocessing``, ``denoising``,
        ``postprocessing``, ``total``, each mapping to a positive float.
    precision_label
        A human-readable label (e.g. ``'BF16'``) used in error messages.

    Returns
    -------
    list[str]
        A list of error strings.  An empty list means the timings are valid.
    """
    errors: list[str] = []

    if not isinstance(timings, dict):
        errors.append(
            f"{precision_label}: run_inference did not return a dict "
            f"(got {type(timings).__name__})"
        )
        return errors

    for key in _REQUIRED_TIMING_KEYS:
        if key not in timings:
            errors.append(f"{precision_label}: missing timing key '{key}'")
        else:
            val = timings[key]
            try:
                fval = float(val)
            except (TypeError, ValueError):
                errors.append(
                    f"{precision_label}: timing key '{key}' is not numeric "
                    f"(got {val!r})"
                )
                continue
            if fval <= 0.0:
                errors.append(
                    f"{precision_label}: timing key '{key}' must be a positive "
                    f"float (got {fval})"
                )

    return errors


# ---------------------------------------------------------------------------
# 3. Bridge: convert run_inference_single dict -> report_generator timing dict
# ---------------------------------------------------------------------------


def _to_report_timings(raw: dict) -> dict:
    """Map the keys returned by ``run_inference_single`` to the keys expected
    by ``report_generator``.

    ``run_inference_single`` returns::

        t_load, t_preprocess, t_denoise, t_postprocess, t_total

    Each of these values is a wall-clock measurement (seconds) produced by
    ``time.perf_counter()`` with ``torch.cuda.synchronize()`` barriers in
    ``run_inference.py``.

    ``report_generator`` expects::

        model_loading, preprocessing, denoising, postprocessing, total
    """
    return {
        "model_loading": float(raw["t_load"]),
        "preprocessing": float(raw["t_preprocess"]),
        "denoising": float(raw["t_denoise"]),
        "postprocessing": float(raw["t_postprocess"]),
        "total": float(raw["t_total"]),
    }


# ---------------------------------------------------------------------------
# 4. Import helpers (try/import pattern)
# ---------------------------------------------------------------------------


def _import_run_inference():
    """Import ``run_inference_single`` from the ``run_inference`` module.

    Uses a try/import pattern: first tries a direct import (works when
    ``scripts/`` is on ``sys.path``), then falls back to
    ``importlib.import_module('scripts.run_inference')``.

    Returns
    -------
    callable
        The ``run_inference_single`` function.

    Raises
    ------
    ImportError
        If the function cannot be found anywhere.
    """
    # The canonical location is scripts/run_inference.py, importable as
    # 'run_inference' when scripts/ is on sys.path.
    try:
        from run_inference import run_inference_single  # type: ignore

        return run_inference_single
    except ImportError:
        pass

    # Fallback: try the module name with full package path.
    try:
        import importlib

        mod = importlib.import_module("scripts.run_inference")
        return mod.run_inference_single  # type: ignore[attr-defined]
    except (ImportError, AttributeError):
        pass

    raise ImportError(
        "Could not import 'run_inference_single' from 'run_inference' or "
        "'scripts.run_inference'. Make sure scripts/run_inference.py is present "
        "and scripts/ is on sys.path."
    )


def _import_generate_test_image():
    """Import ``generate_test_image`` from the ``generate_test_image`` module.

    Uses the same try/import pattern as :func:`_import_run_inference`.

    Returns
    -------
    callable
        The ``generate_test_image`` function.

    Raises
    ------
    ImportError
        If the function cannot be found anywhere.
    """
    try:
        from generate_test_image import generate_test_image  # type: ignore

        return generate_test_image
    except ImportError:
        pass

    try:
        import importlib

        mod = importlib.import_module("scripts.generate_test_image")
        return mod.generate_test_image  # type: ignore[attr-defined]
    except (ImportError, AttributeError):
        pass

    raise ImportError(
        "Could not import 'generate_test_image' from 'generate_test_image' or "
        "'scripts.generate_test_image'. Make sure "
        "scripts/generate_test_image.py is present and scripts/ is on sys.path."
    )


# ---------------------------------------------------------------------------
# 5. Build a fake argparse.Namespace for run_inference_single
# ---------------------------------------------------------------------------


def _make_inference_args(
    image_path: str,
    output_dir: str,
    num_frames: int,
    dt: float,
    cosmos_src: str,
    checkpoint_dir: str,
) -> argparse.Namespace:
    """Build the ``argparse.Namespace`` that ``run_inference_single`` expects.

    Parameters
    ----------
    image_path : str
        Path to the input PNG image.
    output_dir : str
        Directory for output MP4 files.
    num_frames : int
        Number of video frames to generate.
    dt : float
        Diffusion time-step parameter.
    cosmos_src : str
        Path to Cosmos source code checkout.
    checkpoint_dir : str
        Path to local model checkpoints.

    Returns
    -------
    argparse.Namespace
        A namespace with attributes: ``image``, ``output_dir``,
        ``num_frames``, ``dt``, ``cosmos_src``, ``checkpoint_dir``,
        ``precision``.
    """
    ns = argparse.Namespace()
    ns.image = image_path
    ns.output_dir = output_dir
    ns.num_frames = num_frames
    ns.dt = dt
    ns.cosmos_src = cosmos_src
    ns.checkpoint_dir = checkpoint_dir
    ns.precision = None  # set per-run by run_inference_single
    return ns


# ---------------------------------------------------------------------------
# 6. Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Main entry point: parse CLI args, run both precisions, generate report.

    Execution flow:
      1. Parse CLI arguments (--output-dir, --report-path, etc.)
      2. Guard: verify torch and torch.cuda are available
      3. Collect system info (GPU, ROCm, driver, PyTorch, Python)
      4. Generate test input image
      5. Run BF16 inference (timed via run_inference_single)
      6. Run FP16 inference (timed via run_inference_single)
      7. Validate timing dicts (all keys present, all values positive floats)
      8. Generate markdown report (full or partial)
      9. Print summary to stdout
     10. Exit with code 0 if both succeeded, 1 otherwise
    """

    # ------------------------------------------------------------------ #
    # CLI arguments
    # ------------------------------------------------------------------ #
    parser = argparse.ArgumentParser(
        description="Benchmark Cosmos 14B on MI300X (BF16 vs FP16).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output-dir",
        default="output/",
        help="Directory for generated MP4 outputs.",
    )
    parser.add_argument(
        "--report-path",
        default="cosmos_benchmark_results.md",
        help="Path (including filename) to write the markdown report.",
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

    # ------------------------------------------------------------------ #
    # Ensure scripts/ directory is on sys.path so sibling modules import.
    # ------------------------------------------------------------------ #
    _scripts_dir = os.path.dirname(os.path.abspath(__file__))
    if _scripts_dir not in sys.path:
        sys.path.insert(0, _scripts_dir)

    # ------------------------------------------------------------------ #
    # Guard: verify torch is installed and torch.cuda is available.
    # ------------------------------------------------------------------ #
    try:
        import torch
    except ImportError:
        print(
            "ERROR: PyTorch is not installed. "
            "Install it with ROCm support before running this benchmark.",
            file=sys.stderr,
        )
        sys.exit(1)

    if not torch.cuda.is_available():
        print(
            "ERROR: torch.cuda is not available. "
            "This benchmark requires a ROCm-capable AMD GPU (e.g. MI300X). "
            "Ensure the correct ROCm-enabled PyTorch is installed and a GPU "
            "is visible.",
            file=sys.stderr,
        )
        sys.exit(1)

    # ------------------------------------------------------------------ #
    # Import report generators (from subtask 1)
    # ------------------------------------------------------------------ #
    try:
        from report_generator import (  # type: ignore
            generate_partial_report,
            generate_report,
        )
    except ImportError as exc:
        print(
            f"ERROR: Could not import report_generator: {exc}",
            file=sys.stderr,
        )
        sys.exit(1)

    # ================================================================== #
    # Step 1 -- Collect system info
    # ================================================================== #
    print("Collecting system info...")
    system_info = collect_system_info()
    print("[system info]")
    for k, v in system_info.items():
        print(f"  {k}: {v}")
    print()

    # ================================================================== #
    # Step 2 -- Generate test input image
    # ================================================================== #
    print("Generating test input image...")
    try:
        _gen_img_fn = _import_generate_test_image()
        image_path = _gen_img_fn()
        print(f"  Test image: {image_path}\n")
    except Exception as exc:
        # Fall back to the pre-existing output/test_input.png if available.
        fallback_path = os.path.join(
            os.path.dirname(_scripts_dir), "output", "test_input.png"
        )
        if os.path.isfile(fallback_path):
            image_path = fallback_path
            print(
                f"  WARNING: generate_test_image() failed ({exc}); "
                f"using existing {fallback_path}\n"
            )
        else:
            print(
                f"  ERROR: generate_test_image() failed and no fallback image "
                f"exists: {exc}",
                file=sys.stderr,
            )
            sys.exit(1)

    # ================================================================== #
    # Import run_inference_single
    # ================================================================== #
    try:
        run_inference_single = _import_run_inference()
    except ImportError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    # Build the Namespace once; run_inference_single uses it for both runs.
    inference_args = _make_inference_args(
        image_path=image_path,
        output_dir=args.output_dir,
        num_frames=args.num_frames,
        dt=args.dt,
        cosmos_src=args.cosmos_src,
        checkpoint_dir=args.checkpoint_dir,
    )

    # Ensure output directory exists.
    os.makedirs(args.output_dir, exist_ok=True)

    # Initialise timing placeholders and error accumulator.
    bf16_timings: dict | None = None
    fp16_timings: dict | None = None
    errors: list[str] = []

    # ================================================================== #
    # Step 3 -- Run BF16 inference
    # ================================================================== #
    print("Running BF16 inference...")
    try:
        # run_inference_single() returns a dict with keys:
        #   precision, t_load, t_preprocess, t_denoise, t_postprocess,
        #   t_total, output_video
        # Each t_* value is a wall-clock measurement (seconds) produced by
        # time.perf_counter() with torch.cuda.synchronize() barriers:
        #   torch.cuda.synchronize()
        #   t0 = time.perf_counter()
        #   ... GPU work ...
        #   torch.cuda.synchronize()
        #   elapsed = time.perf_counter() - t0
        raw_bf16 = run_inference_single(inference_args, "bf16")

        # Map run_inference_single keys to report_generator keys.
        mapped_bf16 = _to_report_timings(raw_bf16)

        # CRITICAL: validate that all timing values are present and positive.
        # This script must NOT fabricate or hardcode any timing values.
        validation_errors = _validate_timings(mapped_bf16, "BF16")
        if validation_errors:
            for ve in validation_errors:
                print(f"  VALIDATION ERROR: {ve}", file=sys.stderr)
                errors.append(ve)
            # Treat invalid timings as a failure -- do NOT use them.
        else:
            bf16_timings = mapped_bf16
            print(f"  BF16 done -- total: {bf16_timings['total']:.1f}s")
    except Exception as exc:
        err_msg = f"BF16 Error: {type(exc).__name__}: {exc}"
        print(f"  FAILED: {err_msg}", file=sys.stderr)
        traceback.print_exc()
        errors.append(err_msg)

    print()

    # ================================================================== #
    # Step 4 -- Run FP16 inference
    # ================================================================== #
    print("Running FP16 inference...")
    try:
        # Same timing integrity contract as BF16 above:
        # torch.cuda.synchronize() is called before every timer start/stop
        # inside run_inference_single(). No timings are fabricated here.
        raw_fp16 = run_inference_single(inference_args, "fp16")

        # Map run_inference_single keys to report_generator keys.
        mapped_fp16 = _to_report_timings(raw_fp16)

        # CRITICAL: validate that all timing values are present and positive.
        validation_errors = _validate_timings(mapped_fp16, "FP16")
        if validation_errors:
            for ve in validation_errors:
                print(f"  VALIDATION ERROR: {ve}", file=sys.stderr)
                errors.append(ve)
            # Treat invalid timings as a failure -- do NOT use them.
        else:
            fp16_timings = mapped_fp16
            print(f"  FP16 done -- total: {fp16_timings['total']:.1f}s")
    except Exception as exc:
        err_msg = f"FP16 Error: {type(exc).__name__}: {exc}"
        print(f"  FAILED: {err_msg}", file=sys.stderr)
        traceback.print_exc()
        errors.append(err_msg)

    print()

    # ================================================================== #
    # Step 5 -- Generate report (BEFORE exit, even on failure)
    # ================================================================== #
    print("Generating report...")
    both_succeeded = (bf16_timings is not None) and (fp16_timings is not None)

    try:
        if both_succeeded:
            report_path = generate_report(
                system_info,
                bf16_timings,
                fp16_timings,
                output_path=args.report_path,
            )
        else:
            report_path = generate_partial_report(
                system_info,
                bf16_timings,
                fp16_timings,
                error_messages=errors if errors else None,
                output_path=args.report_path,
            )
        print(f"  Report written to: {report_path}\n")
    except Exception as exc:
        print(
            f"  WARNING: Failed to write report: {exc}",
            file=sys.stderr,
        )
        traceback.print_exc()
        report_path = args.report_path  # best-effort path for summary

    # ================================================================== #
    # Step 6 -- Print summary to stdout
    # ================================================================== #
    print("=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)

    if bf16_timings is not None:
        print(f"  BF16 total time : {bf16_timings['total']:.1f}s")
    else:
        print("  BF16            : FAILED")

    if fp16_timings is not None:
        print(f"  FP16 total time : {fp16_timings['total']:.1f}s")
    else:
        print("  FP16            : FAILED")

    if both_succeeded:
        assert bf16_timings is not None  # for type checker
        assert fp16_timings is not None
        bf16_total = bf16_timings["total"]
        fp16_total = fp16_timings["total"]
        if bf16_total <= fp16_total:
            winner = "BF16"
        else:
            winner = "FP16"
        speedup_pct = (
            abs(bf16_total - fp16_total)
            / max(bf16_total, fp16_total)
            * 100
        )
        print(f"  Winner          : {winner} ({speedup_pct:.1f}% faster)")

    if errors:
        print(f"  Errors ({len(errors)}):")
        for e in errors:
            print(f"    - {e}")

    print(f"  Report          : {report_path}")
    print("=" * 60)

    # ================================================================== #
    # Step 7 -- Exit code
    # ================================================================== #
    if both_succeeded:
        sys.exit(0)
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
