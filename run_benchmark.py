import sys, os, time, json, argparse, traceback, threading
import numpy as np
from PIL import Image
import torch
import imageio
from system_info import collect_system_info
from diffusers import Cosmos2_5_PredictBasePipeline

# ROCm / cuBLAS precision setting – must appear before any other torch usage
torch.backends.cuda.matmul.allow_tf32 = False

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(description="Benchmark Cosmos2.5 inference across bf16 and fp16.")
    p.add_argument("--input",      required=True,         help="Path to input image.")
    p.add_argument("--output-dir", default="benchmark_output", help="Directory for outputs.")
    p.add_argument("--num-frames", type=int, default=24,  help="Number of frames to generate.")
    p.add_argument("--dt",         type=float, default=0.2, help="Time delta between frames (seconds).")
    p.add_argument("--model-path", required=True,         help="Path or HF hub ID for the Cosmos2.5 model.")
    p.add_argument("--steps",      type=int, default=35,  help="Number of inference steps.")
    return p

# ---------------------------------------------------------------------------
# Memory-tracking helper
# ---------------------------------------------------------------------------

class VRAMTracker:
    """Polls torch.cuda.memory_allocated() in a background thread."""

    def __init__(self, interval: float = 0.05):
        self.interval = interval
        self._samples = []
        self._stop_event = threading.Event()
        self._thread = None

    def start(self):
        self._samples = []
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop_event.is_set():
            self._samples.append(torch.cuda.memory_allocated())
            time.sleep(self.interval)

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join()

    @property
    def peak(self):
        return max(self._samples) if self._samples else 0

    @property
    def avg(self):
        return (sum(self._samples) / len(self._samples)) if self._samples else 0


# ---------------------------------------------------------------------------
# Benchmark one precision
# ---------------------------------------------------------------------------

def run_precision(model_path: str, input_image: Image.Image,
                  num_frames: int, dt: float, steps: int,
                  precision: str, output_dir: str) -> dict:
    """Run a single precision pass and return a dict of timing + memory stats."""

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16}
    torch_dtype = dtype_map[precision]

    result = {"precision": precision}

    # ------------------------------------------------------------------ #
    # Stage 1 – Model load                                                 #
    # ------------------------------------------------------------------ #
    tracker_load = VRAMTracker()
    torch.cuda.synchronize()
    t0_load = time.perf_counter()
    tracker_load.start()

    pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        use_safetensors=True,
    )
    pipe = pipe.to("cuda")

    tracker_load.stop()
    torch.cuda.synchronize()
    t1_load = time.perf_counter()

    result["load_time_s"]    = t1_load - t0_load
    result["load_vram_peak"] = tracker_load.peak
    result["load_vram_avg"]  = tracker_load.avg

    # ------------------------------------------------------------------ #
    # Stage 2 – First (warm-up) inference                                  #
    # ------------------------------------------------------------------ #
    generator = torch.Generator(device="cuda").manual_seed(42)

    tracker_warmup = VRAMTracker()
    torch.cuda.synchronize()
    t0_warmup = time.perf_counter()
    tracker_warmup.start()

    output = pipe(
        image=input_image,
        num_frames=num_frames,
        guidance_scale=7.0,
        num_inference_steps=steps,
        generator=generator,
    )

    tracker_warmup.stop()
    torch.cuda.synchronize()
    t1_warmup = time.perf_counter()

    frames = output.frames[0]
    assert len(frames) == num_frames, (
        f"Expected {num_frames} frames, got {len(frames)}"
    )

    result["warmup_time_s"]    = t1_warmup - t0_warmup
    result["warmup_vram_peak"] = tracker_warmup.peak
    result["warmup_vram_avg"]  = tracker_warmup.avg

    # ------------------------------------------------------------------ #
    # Stage 3 – Timed inference                                            #
    # ------------------------------------------------------------------ #
    generator2 = torch.Generator(device="cuda").manual_seed(42)

    tracker_infer = VRAMTracker()
    torch.cuda.synchronize()
    t0_infer = time.perf_counter()
    tracker_infer.start()

    output = pipe(
        image=input_image,
        num_frames=num_frames,
        guidance_scale=7.0,
        num_inference_steps=steps,
        generator=generator2,
    )

    tracker_infer.stop()
    torch.cuda.synchronize()
    t1_infer = time.perf_counter()

    frames = output.frames[0]
    assert len(frames) == num_frames, (
        f"Expected {num_frames} frames, got {len(frames)}"
    )

    result["infer_time_s"]    = t1_infer - t0_infer
    result["infer_vram_peak"] = tracker_infer.peak
    result["infer_vram_avg"]  = tracker_infer.avg

    # ------------------------------------------------------------------ #
    # Stage 4 – Video save                                                 #
    # ------------------------------------------------------------------ #
    os.makedirs(output_dir, exist_ok=True)
    video_path = os.path.join(output_dir, f"output_{precision}.mp4")
    fps = 1.0 / dt

    # Convert PIL frames to numpy uint8 arrays for imageio
    np_frames = [np.array(f) for f in frames]

    tracker_save = VRAMTracker()
    torch.cuda.synchronize()
    t0_save = time.perf_counter()
    tracker_save.start()

    imageio.mimwrite(video_path, np_frames, fps=fps, format="mp4")

    tracker_save.stop()
    torch.cuda.synchronize()
    t1_save = time.perf_counter()

    # File integrity check
    assert os.path.exists(video_path), f"Video file not found: {video_path}"
    assert os.path.getsize(video_path) > 0, f"Video file is empty: {video_path}"

    result["save_time_s"]    = t1_save - t0_save
    result["save_vram_peak"] = tracker_save.peak
    result["save_vram_avg"]  = tracker_save.avg
    result["video_path"]     = video_path

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = build_parser()
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load input image once
    input_image = Image.open(args.input).convert("RGB")

    # Collect system info
    sys_info = collect_system_info()

    all_results = []
    errors = {}

    for precision in ["bf16", "fp16"]:
        print(f"\n{'='*60}")
        print(f"Running precision: {precision}")
        print(f"{'='*60}")
        try:
            res = run_precision(
                model_path=args.model_path,
                input_image=input_image,
                num_frames=args.num_frames,
                dt=args.dt,
                steps=args.steps,
                precision=precision,
                output_dir=args.output_dir,
            )
            all_results.append(res)
            print(f"  load     : {res['load_time_s']:.2f} s")
            print(f"  warm-up  : {res['warmup_time_s']:.2f} s")
            print(f"  inference: {res['infer_time_s']:.2f} s")
            print(f"  save     : {res['save_time_s']:.2f} s")
        except Exception:
            tb = traceback.format_exc()
            errors[precision] = tb
            print(f"  FAILED ({precision}):\n{tb}")
        finally:
            # Cleanup between precision runs
            try:
                del pipe, output  # noqa: F821
            except NameError:
                pass
            torch.cuda.empty_cache()

    # Determine faster precision when both succeed
    faster_precision = None
    if len(all_results) == 2:
        times = {r["precision"]: r["infer_time_s"] for r in all_results}
        faster_precision = min(times, key=times.get)

    # Build JSON payload
    report = {
        "system_info": sys_info,
        "results": all_results,
        "errors": errors,
        "faster_precision": faster_precision,
    }

    json_path = os.path.join(args.output_dir, "timing_results.json")
    with open(json_path, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nResults written to {json_path}")

    # Exit code: 0 if at least one precision succeeded, else 1
    if all_results:
        sys.exit(0)
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
