# /workspace/benchmark_functions.py
# Benchmark helper functions for Cosmos 2.5 Predict 14B on AMD MI300X.
# All timing uses time.perf_counter() per team Rule 3.

import time
import os
import numpy as np
import torch


def sync_and_time():
    """Synchronize CUDA and return wall-clock time."""
    torch.cuda.synchronize()
    return time.perf_counter()


def preprocess_image(image_path, num_frames, dtype, dt):
    """
    Load an image from disk, resize, normalize, and convert to a
    5-D CUDA tensor suitable for video-diffusion pipelines.

    Args:
        image_path: Path to the input image file.
        num_frames: Number of temporal frames to replicate.
        dtype: torch dtype (e.g. torch.bfloat16).
        dt: Simulation timestep (unused here, kept for API symmetry).

    Returns:
        Tuple of (img_tensor, preprocess_elapsed, metadata).
    """
    t0 = sync_and_time()

    from PIL import Image

    img = Image.open(image_path).convert("RGB")
    original_size = img.size  # (W, H)

    target_size = (1024, 576)  # (W, H) — ADJUST for actual Cosmos config
    img = img.resize(target_size, Image.LANCZOS)

    # Convert to float32 numpy array in [0, 1]
    img_np = np.array(img).astype(np.float32) / 255.0

    # Normalize to [-1, 1]
    img_np = img_np * 2.0 - 1.0

    # HWC -> CHW
    img_tensor = torch.from_numpy(img_np).permute(2, 0, 1)  # [C, H, W]

    # Add batch and temporal dims -> [1, C, 1, H, W]
    img_tensor = img_tensor.unsqueeze(0).unsqueeze(2)

    # Replicate along temporal axis if needed
    if num_frames > 1:
        img_tensor = img_tensor.repeat(1, 1, num_frames, 1, 1)

    # Move to device with requested precision
    img_tensor = img_tensor.to(dtype=dtype, device="cuda")

    t1 = sync_and_time()
    preprocess_elapsed = t1 - t0

    metadata = {
        "original_size": original_size,
        "target_size": target_size,
        "num_frames": num_frames,
        "dtype": str(dtype),
    }

    return (img_tensor, preprocess_elapsed, metadata)


def run_denoising(pipeline, input_tensor, steps, num_frames, dt, timing_result):
    """
    Execute the denoising loop, either step-by-step through the scheduler
    or via a single pipeline call as fallback.

    Args:
        pipeline: The diffusion pipeline (must expose .scheduler and .unet,
                  or be callable as a fallback).
        input_tensor: Latent tensor to denoise, shape [B, C, F, H, W].
        steps: Number of denoising steps.
        num_frames: Number of video frames (informational).
        dt: Simulation timestep (informational).
        timing_result: Optional object to store per-step timing on;
                       must have a .denoise_step_times attribute if used.

    Returns:
        Tuple of (output, denoise_elapsed).
    """
    t0 = sync_and_time()

    denoise_step_times = []
    output = None
    latents = input_tensor

    try:
        # ---- Scheduler-based denoising loop ----
        scheduler = pipeline.scheduler
        scheduler.set_timesteps(steps)

        for i, t_step in enumerate(scheduler.timesteps):
            step_t0 = sync_and_time()

            # Forward pass through the denoising network
            noise_pred = pipeline.unet(latents, t_step)  # ADJUST: actual model forward call

            # Scheduler step to update latents
            latents = scheduler.step(noise_pred, t_step, latents).prev_sample  # ADJUST

            step_t1 = sync_and_time()
            denoise_step_times.append(step_t1 - step_t0)

        output = latents

    except (AttributeError, TypeError):
        # ---- Fallback: treat pipeline as a single callable ----
        fallback_t0 = sync_and_time()
        output = pipeline(input_tensor, num_inference_steps=steps)
        fallback_t1 = sync_and_time()
        denoise_step_times.append(fallback_t1 - fallback_t0)

    t1 = sync_and_time()
    denoise_elapsed = t1 - t0

    # Attach per-step timings to the result object when available
    if timing_result is not None and hasattr(timing_result, "denoise_step_times"):
        timing_result.denoise_step_times = denoise_step_times

    return (output, denoise_elapsed)


def postprocess_and_save(output, pipeline_or_vae, output_dir, precision, dt, timing_result):
    """
    Decode latents through the VAE, denormalize, and save as MP4 + PNGs.

    Args:
        output: Latent tensor from the denoising stage.
        pipeline_or_vae: Object with .decode() (VAE) or .vae.decode()
                         (pipeline), or None (skip decode).
        output_dir: Directory to write video and frame files into.
        precision: String label used in output filenames (e.g. "bf16").
        dt: Simulation timestep, used to derive output FPS.
        timing_result: Optional object (unused here, reserved for future).

    Returns:
        postprocess_elapsed: Wall-clock seconds for the entire post-process.
    """
    t0 = sync_and_time()

    import imageio
    from PIL import Image

    # ---------- VAE decode ----------
    decoded = None
    try:
        if hasattr(pipeline_or_vae, "decode"):
            decoded = pipeline_or_vae.decode(output)  # ADJUST: VAE direct decode
        elif hasattr(pipeline_or_vae, "vae"):
            decoded = pipeline_or_vae.vae.decode(output)  # ADJUST: pipeline.vae decode
        else:
            decoded = output
    except Exception:
        decoded = output

    # ---------- Tensor -> numpy ----------
    frames_np = None

    if isinstance(decoded, torch.Tensor) and decoded.ndim >= 4:
        if decoded.ndim == 5:
            # Shape [B, C, F, H, W] -> take first batch -> [C, F, H, W]
            # Then permute to [F, H, W, C]
            frames = decoded[0].permute(1, 2, 3, 0)
        elif decoded.ndim == 4:
            # Shape [B, C, H, W] -> take first batch -> [C, H, W]
            # Permute to [H, W, C], then add frame dim -> [1, H, W, C]
            frames = decoded[0].permute(1, 2, 0).unsqueeze(0)
        else:
            frames = decoded

        frames_np = frames.detach().cpu().float().numpy()

    elif isinstance(decoded, np.ndarray):
        frames_np = decoded.astype(np.float32)
    else:
        # Last-resort dummy: single 64x64 black frame
        frames_np = np.zeros((1, 64, 64, 3), dtype=np.float32)

    # ---------- Denormalize [-1, 1] -> [0, 255] uint8 ----------
    frames_np = np.clip((frames_np + 1.0) / 2.0 * 255.0, 0, 255).astype(np.uint8)

    # ---------- Save MP4 ----------
    os.makedirs(output_dir, exist_ok=True)
    video_path = os.path.join(output_dir, f"output_{precision}.mp4")

    if dt > 0:
        fps = max(1, int(1.0 / dt))
    else:
        fps = 24

    with imageio.get_writer(video_path, fps=fps) as writer:
        for frame_idx in range(frames_np.shape[0]):
            frame = frames_np[frame_idx]
            writer.append_data(frame)

    # ---------- Save PNGs ----------
    frames_dir = os.path.join(output_dir, f"frames_{precision}")
    os.makedirs(frames_dir, exist_ok=True)

    for i in range(frames_np.shape[0]):
        frame_path = os.path.join(frames_dir, f"frame_{i:04d}.png")
        Image.fromarray(frames_np[i]).save(frame_path)

    t1 = sync_and_time()
    postprocess_elapsed = t1 - t0

    return postprocess_elapsed


# END OF FILE — benchmark_functions.py — 4 functions defined:
# sync_and_time, preprocess_image, run_denoising, postprocess_and_save
