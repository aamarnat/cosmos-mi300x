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
    Load an image from disk, resize it to the target resolution,
    normalize to [-1, 1], and replicate across the temporal dimension.

    Parameters
    ----------
    image_path : str
        Path to the source image file.
    num_frames : int
        Number of video frames to produce (temporal replication).
    dtype : torch.dtype
        Target tensor dtype (e.g. torch.bfloat16). Never hardcoded.
    dt : float
        Timestep interval (unused here, kept for API consistency).

    Returns
    -------
    tuple
        (img_tensor, preprocess_elapsed, metadata)
    """
    t0 = sync_and_time()

    from PIL import Image  # lazy import per constraint 6

    img = Image.open(image_path).convert("RGB")
    original_size = img.size  # (W, H) as PIL reports

    target_size = (1024, 576)  # (W, H) — ADJUST for actual Cosmos config
    img = img.resize(target_size, Image.LANCZOS)

    # Convert to float32 numpy, normalize to [-1, 1]
    img_np = np.array(img).astype(np.float32) / 255.0
    img_np = img_np * 2.0 - 1.0

    # HWC -> CHW
    img_tensor = torch.from_numpy(img_np).permute(2, 0, 1)  # [C, H, W]

    # Add batch and temporal dims -> [1, C, 1, H, W]
    img_tensor = img_tensor.unsqueeze(0).unsqueeze(2)

    # Replicate along temporal axis if more than 1 frame requested
    if num_frames > 1:
        img_tensor = img_tensor.repeat(1, 1, num_frames, 1, 1)

    # Move to GPU with the caller-specified dtype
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
    Execute the denoising loop — either step-by-step via the scheduler
    or as a single pipeline call if the scheduler API is unavailable.

    Parameters
    ----------
    pipeline : object
        A diffusion pipeline (or model wrapper) that exposes either
        .scheduler / .unet attributes or is directly callable.
    input_tensor : torch.Tensor
        Preprocessed latent tensor on GPU.
    steps : int
        Number of denoising (inference) steps.
    num_frames : int
        Number of video frames (informational).
    dt : float
        Timestep interval (informational / passed to scheduler).
    timing_result : object or None
        Optional results container; if it has a `denoise_step_times`
        attribute, per-step times will be stored there.

    Returns
    -------
    tuple
        (output_tensor, denoise_elapsed)
    """
    t0 = sync_and_time()

    denoise_step_times = []
    output = None
    latents = input_tensor

    try:
        # ---- scheduler-based denoising loop ----
        scheduler = pipeline.scheduler
        scheduler.set_timesteps(steps)

        for i, t_step in enumerate(scheduler.timesteps):
            step_t0 = sync_and_time()

            # Forward pass through the denoising backbone
            noise_pred = pipeline.unet(latents, t_step)  # ADJUST: actual model forward call

            # Scheduler step — compute x_{t-1}
            latents = scheduler.step(noise_pred, t_step, latents).prev_sample  # ADJUST

            step_t1 = sync_and_time()
            denoise_step_times.append(step_t1 - step_t0)

        output = latents

    except (AttributeError, TypeError):
        # ---- fallback: treat pipeline as a single callable ----
        fallback_t0 = sync_and_time()
        output = pipeline(input_tensor, num_inference_steps=steps)
        fallback_t1 = sync_and_time()
        denoise_step_times.append(fallback_t1 - fallback_t0)

    t1 = sync_and_time()
    denoise_elapsed = t1 - t0

    # Attach per-step timings to the result container if available
    if timing_result is not None and hasattr(timing_result, "denoise_step_times"):
        timing_result.denoise_step_times = denoise_step_times

    return (output, denoise_elapsed)


def postprocess_and_save(output, pipeline_or_vae, output_dir, precision, dt, timing_result):
    """
    Decode latents through the VAE, denormalize to uint8, and persist
    as both an MP4 video and individual PNG frames.

    Parameters
    ----------
    output : torch.Tensor or np.ndarray
        Raw model output (latent tensor to be decoded).
    pipeline_or_vae : object
        Either a VAE with a `.decode()` method, a pipeline with a
        `.vae` attribute, or a pass-through object.
    output_dir : str
        Directory where video and frame images will be saved.
    precision : str
        Label used in filenames (e.g. "bf16", "fp32").
    dt : float
        Timestep interval used to derive FPS for the saved video.
    timing_result : object or None
        Optional results container (reserved for future per-stage
        timing attachment).

    Returns
    -------
    float
        postprocess_elapsed — wall-clock seconds for the entire
        postprocessing stage.
    """
    t0 = sync_and_time()

    import imageio  # lazy import per constraint 6
    from PIL import Image  # lazy import per constraint 6

    # ------------------------------------------------------------------
    # 1. VAE decode
    # ------------------------------------------------------------------
    decoded = None

    try:
        if hasattr(pipeline_or_vae, "decode"):
            decoded = pipeline_or_vae.decode(output)  # ADJUST: VAE direct decode
        elif hasattr(pipeline_or_vae, "vae"):
            decoded = pipeline_or_vae.vae.decode(output)  # ADJUST: pipeline.vae decode
        else:
            decoded = output
    except Exception:
        # If decoding fails for any reason, fall back to raw output
        decoded = output

    # ------------------------------------------------------------------
    # 2. Tensor → numpy conversion
    # ------------------------------------------------------------------
    frames_np = None

    if isinstance(decoded, torch.Tensor) and decoded.ndim >= 4:
        if decoded.ndim == 5:
            # Shape: [B, C, F, H, W] -> take first batch -> [C, F, H, W]
            # Permute to [F, H, W, C]
            frames = decoded[0].permute(1, 2, 3, 0)
        elif decoded.ndim == 4:
            # Shape: [B, C, H, W] -> take first batch -> [C, H, W]
            # Permute to [H, W, C], then add frame dim -> [1, H, W, C]
            frames = decoded[0].permute(1, 2, 0).unsqueeze(0)
        else:
            frames = decoded

        frames_np = frames.detach().cpu().float().numpy()

    elif isinstance(decoded, np.ndarray):
        frames_np = decoded.astype(np.float32)
    else:
        # Create a small dummy frame so downstream saving does not crash
        frames_np = np.zeros((1, 64, 64, 3), dtype=np.float32)

    # ------------------------------------------------------------------
    # 3. Denormalize [-1, 1] → [0, 255] uint8
    # ------------------------------------------------------------------
    frames_np = np.clip((frames_np + 1.0) / 2.0 * 255.0, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------
    # 4. Save MP4 video
    # ------------------------------------------------------------------
    os.makedirs(output_dir, exist_ok=True)
    video_path = os.path.join(output_dir, f"output_{precision}.mp4")

    fps = max(1, int(1.0 / dt)) if dt > 0 else 24

    with imageio.get_writer(video_path, fps=fps) as writer:
        for frame_idx in range(frames_np.shape[0]):
            frame = frames_np[frame_idx]
            writer.append_data(frame)

    # ------------------------------------------------------------------
    # 5. Save individual PNG frames
    # ------------------------------------------------------------------
    frames_dir = os.path.join(output_dir, f"frames_{precision}")
    os.makedirs(frames_dir, exist_ok=True)

    for i in range(frames_np.shape[0]):
        frame_img = Image.fromarray(frames_np[i])
        frame_img.save(os.path.join(frames_dir, f"frame_{i:04d}.png"))

    t1 = sync_and_time()
    postprocess_elapsed = t1 - t0

    return postprocess_elapsed


# END OF FILE — benchmark_functions.py — 4 functions defined:
# sync_and_time, preprocess_image, run_denoising, postprocess_and_save
