import sys, os, time, argparse, subprocess
try:
    import torch
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available"); sys.exit(1)
except ImportError:
    print("ERROR: PyTorch not installed"); sys.exit(1)

_scripts_dir = os.path.dirname(os.path.abspath(__file__))
if _scripts_dir not in sys.path:
    sys.path.insert(0, _scripts_dir)

from report_generator import generate_report, generate_partial_report
from run_inference import run_inference_single

REQUIRED_TIMING_KEYS = ["model_loading", "preprocessing", "denoising", "postprocessing", "total"]

_KEY_MAP = {
    "t_load": "model_loading",
    "t_preprocess": "preprocessing",
    "t_denoise": "denoising",
    "t_postprocess": "postprocessing",
    "t_total": "total",
}


def collect_system_info() -> dict:
    info = {}
    info["gpu_name"] = torch.cuda.get_device_name(0)
    info["gpu_memory_gb"] = f"{torch.cuda.get_device_properties(0).total_mem / (1024**3):.1f}"
    try:
        with open("/opt/rocm/.info/version") as f:
            info["rocm_version"] = f.read().strip()
    except Exception:
        info["rocm_version"] = "unknown"
    try:
        out = subprocess.check_output(["rocm-smi", "--version"], stderr=subprocess.STDOUT, timeout=10)
        lines = out.decode().strip().splitlines()
        info["driver_version"] = lines[0].strip() if lines else "unknown"
    except Exception:
        info["driver_version"] = "unknown"
    info["pytorch_version"] = torch.__version__
    info["python_version"] = sys.version.split()[0]
    info["rocm_arch"] = os.environ.get("PYTORCH_ROCM_ARCH", "gfx942")
    return info


def validate_timings(timings, label) -> dict:
    if not isinstance(timings, dict):
        raise ValueError(f"{label}: invalid timings — expected dict, got {type(timings).__name__}")
    for key in REQUIRED_TIMING_KEYS:
        if key not in timings:
            raise ValueError(f"{label}: invalid timings — missing key '{key}'")
        v = timings[key]
        if not isinstance(v, (int, float)) or v <= 0:
            raise ValueError(f"{label}: invalid timings — key '{key}' must be a positive number, got {v!r}")
    return timings


def _map_timings(raw: dict) -> dict:
    return {_KEY_MAP[k]: float(raw[k]) for k in _KEY_MAP}


def _build_inference_args(output_dir: str) -> argparse.Namespace:
    ns = argparse.Namespace()
    ns.image = os.path.join(output_dir, "test_input.png")
    ns.output_dir = output_dir
    ns.num_frames = 24
    ns.dt = 0.2
    ns.cosmos_src = os.environ.get("COSMOS_SRC", "")
    ns.checkpoint_dir = os.environ.get("CHECKPOINT_DIR", "")
    ns.precision = None
    return ns


def run_inference(precision: str, output_dir: str) -> dict:
    args = _build_inference_args(output_dir)
    raw = run_inference_single(args, precision)
    return _map_timings(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cosmos 14B MI300X Benchmark")
    parser.add_argument("--output-dir", default="output/")
    parser.add_argument("--report-path", default="cosmos_benchmark_results.md")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("Collecting system info...")
    system_info = collect_system_info()
    for k, v in system_info.items():
        print(f"  {k}: {v}")

    # Map system_info keys to what report_generator expects
    report_info = {
        "gpu_name": system_info["gpu_name"],
        "gpu_memory": f"{system_info['gpu_memory_gb']} GB",
        "rocm_version": system_info["rocm_version"],
        "driver_version": system_info["driver_version"],
        "pytorch_version": system_info["pytorch_version"],
        "python_version": system_info["python_version"],
        "rocm_arch": system_info["rocm_arch"],
    }

    bf16_timings = None
    fp16_timings = None
    errors = []

    print("Running BF16 inference...")
    try:
        bf16_timings = run_inference(precision="bf16", output_dir=args.output_dir)
        validate_timings(bf16_timings, "BF16")
        print(f"  BF16 total: {bf16_timings['total']:.1f}s")
    except Exception as e:
        bf16_timings = None
        errors.append(str(e))
        print(f"  BF16 FAILED: {e}")

    print("Running FP16 inference...")
    try:
        fp16_timings = run_inference(precision="fp16", output_dir=args.output_dir)
        validate_timings(fp16_timings, "FP16")
        print(f"  FP16 total: {fp16_timings['total']:.1f}s")
    except Exception as e:
        fp16_timings = None
        errors.append(str(e))
        print(f"  FP16 FAILED: {e}")

    print("Generating report...")
    both_ok = bf16_timings is not None and fp16_timings is not None
    if both_ok:
        generate_report(report_info, bf16_timings, fp16_timings, output_path=args.report_path)
    else:
        generate_partial_report(report_info, bf16_timings, fp16_timings,
                                error_messages=errors, output_path=args.report_path)

    # Summary
    print("=" * 50)
    if bf16_timings is not None:
        print(f"  BF16 total time: {bf16_timings['total']:.1f}s")
    else:
        print("  BF16: FAILED")
    if fp16_timings is not None:
        print(f"  FP16 total time: {fp16_timings['total']:.1f}s")
    else:
        print("  FP16: FAILED")
    if both_ok:
        bf_t, fp_t = bf16_timings["total"], fp16_timings["total"]
        winner = "BF16" if bf_t <= fp_t else "FP16"
        pct = abs(bf_t - fp_t) / max(bf_t, fp_t) * 100
        print(f"  Faster: {winner} ({pct:.1f}%)")
    print(f"  Report: {args.report_path}")
    print("=" * 50)

    sys.exit(0 if both_ok else 1)
