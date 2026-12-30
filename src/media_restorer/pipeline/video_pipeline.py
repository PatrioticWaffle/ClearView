"""Scene-aware, crash-resilient video restoration & upscaling pipeline for 16 GB ROCm VRAM.

Supports:
- Automated hard-cut scene detection (PySceneDetect / HSV fallback) so temporal locking
  and optical-flow interpolation never smear across scene boundaries.
- Crash-resilient atomic PNG frame checkpointing on disk (resume from last completed frame).
- Pass-by-pass GPU offloading across Segmenter -> ProPainter/FFC Inpaint -> Spandrel/Compact
  Tiled Upscaler -> ControlNet Tile -> FaceDetailer -> Temporal Consistency Lock ->
  Wavelet/Reinhard Color Fix + Film Grain -> RIFE/Optical-Flow Frame Interpolation.
- Native VAAPI (`h264_vaapi` / `hevc_vaapi`) or `libx264` final encode with lossless audio copy.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from media_restorer.config import AppConfig
from media_restorer.pipeline.generative import (
    ControlNetTileStage,
    FaceDetailerStage,
    ProPainterVideoAdapter,
    SDXLInpaintStage,
)
from media_restorer.pipeline.postprocessing import postprocess_frame
from media_restorer.pipeline.preprocessing import preprocess_frame
from media_restorer.pipeline.stages import InpainterStage, SegmenterStage, UpscalerStage
from media_restorer.pipeline.video_temporal import (
    FrameInterpolator,
    SceneRange,
    TemporalConsistencyLocker,
    detect_video_scenes,
)
from media_restorer.utils.device import describe_device, resolve_device, resolve_dtype
from media_restorer.utils.image_ops import temporal_smooth_masks

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".ts"}


@dataclass(frozen=True)
class VideoMetadata:
    width: int
    height: int
    fps_str: str
    fps_float: float
    frame_count: int | None
    has_audio: bool


def _parse_fps(fps_str: str) -> float:
    if "/" in fps_str:
        a, b = fps_str.split("/", 1)
        denom = float(b) if float(b) != 0 else 1.0
        return float(a) / denom
    return float(fps_str)


def probe_video(path: Path) -> VideoMetadata:
    """Inspect video dimensions, FPS, frame count, and audio presence using ffprobe."""
    if not shutil.which("ffprobe") or not shutil.which("ffmpeg"):
        raise RuntimeError("Both 'ffmpeg' and 'ffprobe' must be installed and on PATH.")

    cmd = ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    info = json.loads(proc.stdout)

    v_stream = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    if v_stream is None:
        raise ValueError(f"No video stream found in {path}")
    has_audio = any(s.get("codec_type") == "audio" for s in info.get("streams", []))

    width = int(v_stream["width"])
    height = int(v_stream["height"])
    fps_str = v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "30/1"
    nb_frames_raw = v_stream.get("nb_frames")
    frame_count = int(nb_frames_raw) if nb_frames_raw and str(nb_frames_raw).isdigit() else None

    return VideoMetadata(
        width=width,
        height=height,
        fps_str=fps_str,
        fps_float=_parse_fps(fps_str),
        frame_count=frame_count,
        has_audio=has_audio,
    )


def _atomic_write_png(path: Path, rgb: np.ndarray) -> None:
    tmp = path.with_suffix(".tmp.png")
    ok = cv2.imwrite(str(tmp), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError(f"Failed to write frame checkpoint: {path}")
    os.replace(tmp, path)


def _process_chunk_stages(
    raw_chunk: list[np.ndarray],
    cfg: AppConfig,
    device,
    dtype,
    locker: TemporalConsistencyLocker,
    seed_offset: int,
) -> list[np.ndarray]:
    """Run all configured stages on a chunk of frames from a single scene with VRAM offloading."""
    orig_chunk = [f.copy() for f in raw_chunk]
    work = [preprocess_frame(f, cfg.preprocess) for f in raw_chunk]

    # Pass 1: Segmentation + temporal mask smoothing
    if cfg.segmenter.enabled:
        with SegmenterStage(cfg.segmenter, device, dtype) as seg:
            masks = [seg.predict_mask(f) for f in work]
        masks = temporal_smooth_masks(masks, window=cfg.video.temporal_mask_window)
    else:
        masks = [np.zeros(f.shape[:2], dtype=np.uint8) for f in work]

    # Pass 2: Inpainting (ProPainter for video -> SDXL -> FFCInpainter)
    if cfg.inpainter.enabled and any(m.any() for m in masks):
        inpainted = None
        if cfg.inpainter.backend == "propainter":
            adapter = ProPainterVideoAdapter(cfg.inpainter)
            inpainted = adapter.inpaint_scene(work, masks)
        if inpainted is not None:
            work = inpainted
        elif cfg.inpainter.backend == "sdxl" and cfg.inpainter.sdxl_model_path:
            with SDXLInpaintStage(cfg.inpainter, cfg.runtime, device, dtype) as sdxl:
                work = [sdxl.inpaint_frame(f, m) if m.any() else f for f, m in zip(work, masks)]
        else:
            with InpainterStage(cfg.inpainter, device, dtype) as inp_s:
                work = [inp_s.inpaint_frame(f, m) if m.any() else f for f, m in zip(work, masks)]

    # Color reference for post-processing: the inpainted frames, not the raw input. The raw input's
    # low frequencies inside masked regions are the mosaic/bar itself, so matching against it would
    # paint the censor blocks back over the restored area.
    color_refs = [f.copy() for f in work]

    # Pass 3: Tiled Upscaling (Spandrel ESRGAN/SwinIR/HAT/DAT/SPAN or CompactSPANUpscaler)
    if cfg.upscaler.enabled:
        with UpscalerStage(cfg.upscaler, device, dtype) as up:
            work = [up.upscale_frame(f) for f in work]

    # Pass 4: Optional ControlNet Tile detail hallucination pass
    if cfg.generative.enabled and cfg.generative.creativity > 0.01:
        with ControlNetTileStage(cfg.generative, cfg.runtime, device, dtype) as cn:
            work = [cn.refine_frame(f) for f in work]

    # Pass 5: Optional Face / Anatomy Detailer
    if cfg.face_detailer.enabled:
        with FaceDetailerStage(cfg.face_detailer, device) as fd:
            work = [fd.restore_frame(f) for f in work]

    # Pass 6: Temporal Consistency Locking + Color/Grain Matching
    final_frames: list[np.ndarray] = []
    for i, (orig_f, ref_f, rest_f) in enumerate(zip(orig_chunk, color_refs, work)):
        # Optical flow still runs on the untouched input; only color matching uses the inpainted reference.
        locked = locker.apply(orig_f, rest_f)
        polished = postprocess_frame(
            locked, ref_f, cfg.postprocess, frame_seed=cfg.runtime.seed + seed_offset + i, device=device
        )
        final_frames.append(polished)

    return final_frames


def expand_with_interpolation(
    frames: list[np.ndarray],
    prev_tail: np.ndarray | None,
    interpolator: FrameInterpolator,
    mult: int,
) -> tuple[list[np.ndarray], np.ndarray | None]:
    """Expand restored frames to exactly ``len(frames) * mult`` output frames.

    Each input frame is preceded by ``mult - 1`` in-between frames interpolated from the previous
    frame. At a scene start (``prev_tail is None``) there is nothing to interpolate from, so the first
    frame is held for ``mult`` slots instead. Keeping the count fixed keeps audio in sync and lets crash
    recovery map input chunks to output frame indices.

    Returns (frames_to_write, new_prev_tail).
    """
    if not frames:
        return [], prev_tail
    if mult <= 1:
        return list(frames), frames[-1]

    out: list[np.ndarray] = []
    for f_curr in frames:
        for step in range(1, mult):
            if prev_tail is None:
                out.append(f_curr)
            else:
                out.append(interpolator.interpolate_pair(prev_tail, f_curr, t=step / float(mult)))
        out.append(f_curr)
        prev_tail = f_curr
    return out, prev_tail


def _encode_png_sequence(
    frames_dir: Path,
    orig_video: Path,
    output_path: Path,
    out_fps: float,
    has_audio: bool,
    cfg: AppConfig,
) -> None:
    def _build_cmd(codec: str) -> list[str]:
        is_vaapi = codec.endswith("_vaapi")
        is_nvenc = codec.endswith("_nvenc")
        cmd = ["ffmpeg", "-y", "-v", "error"]
        if is_vaapi:
            cmd += ["-vaapi_device", "/dev/dri/renderD128"]
        cmd += [
            "-framerate",
            f"{out_fps:.6f}",
            "-i",
            str(frames_dir / "frame_%08d.png"),
        ]
        if has_audio:
            cmd += ["-i", str(orig_video), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy"]

        if is_vaapi:
            cmd += [
                "-vf",
                "format=nv12,hwupload",
                "-c:v",
                codec,
                "-qp",
                str(cfg.video.crf),
                str(output_path),
            ]
        elif is_nvenc:
            cmd += [
                "-c:v",
                codec,
                "-preset",
                "p5",
                "-rc",
                "vbr",
                "-cq",
                str(cfg.video.crf),
                "-pix_fmt",
                cfg.video.pix_fmt,
                str(output_path),
            ]
        else:
            cmd += [
                "-c:v",
                codec,
                "-crf",
                str(cfg.video.crf),
                "-pix_fmt",
                cfg.video.pix_fmt,
                str(output_path),
            ]
        return cmd

    proc = subprocess.run(_build_cmd(cfg.video.codec), capture_output=True, text=True)
    if proc.returncode != 0 and cfg.video.codec != "libx264":
        print(f"[VideoPipeline] Hardware encoder '{cfg.video.codec}' unavailable; falling back to libx264.")
        proc = subprocess.run(_build_cmd("libx264"), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg encode failed ({cfg.video.codec}): {proc.stderr[-400:]}")


def process_video(
    input_path: str | Path,
    output_path: str | Path,
    cfg: AppConfig,
) -> Path:
    """Restore, temporally lock, optionally interpolate, and upscale a video with crash recovery."""
    inp = Path(input_path)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    meta = probe_video(inp)
    device = resolve_device(cfg.runtime.device)
    dtype = resolve_dtype(cfg.runtime.dtype, device)
    print(
        f"[VideoPipeline] {inp.name}: {meta.width}x{meta.height} @ {meta.fps_float:.2f} fps "
        f"(audio={meta.has_audio}) on {describe_device(device)} ({dtype})"
    )

    # 1. Automated Scene Detection so optical flow & temporal locks reset at hard cuts.
    scenes: list[SceneRange] = []
    if cfg.temporal.scene_detection:
        scenes = detect_video_scenes(inp, threshold=cfg.temporal.scene_threshold)
        print(f"[VideoPipeline] Detected {len(scenes)} scene(s)")

    # Deterministic crash-recovery cache folder keyed to input filename + size.
    key = hashlib.sha1(f"{inp.resolve()}:{inp.stat().st_size}".encode("utf-8")).hexdigest()[:10]
    cache_root = Path(cfg.video.work_dir) / f"{inp.stem}_{key}"
    frames_dir = cache_root / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(inp))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {inp}")

    total_frames = meta.frame_count or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if not scenes:
        scenes = [SceneRange(0, total_frames if total_frames > 0 else 10**9)]

    locker = TemporalConsistencyLocker(cfg.temporal)
    interpolator = FrameInterpolator(cfg.interpolation)
    mult = max(2, int(cfg.interpolation.multiplier)) if cfg.interpolation.enabled else 1

    out_frame_idx = 0
    pbar = tqdm(total=total_frames if total_frames > 0 else None, desc="Restoring video", unit="frame")

    try:
        for scene in scenes:
            # Hard cut boundary: reset temporal memory and optical-flow state cleanly.
            locker.reset()
            prev_tail_frame: np.ndarray | None = None
            cur_idx = scene.start_frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, cur_idx)

            while cur_idx < scene.end_frame:
                chunk_target = min(cfg.video.chunk_size, scene.end_frame - cur_idx)

                # Crash recovery: check if all output PNGs for this chunk already exist on disk.
                expected_out_count = chunk_target * mult
                if (
                    cfg.video.crash_recovery
                    and chunk_target > 0
                    and all((frames_dir / f"frame_{out_frame_idx + k:08d}.png").is_file() for k in range(expected_out_count))
                ):
                    last_saved = cv2.imread(
                        str(frames_dir / f"frame_{out_frame_idx + expected_out_count - 1:08d}.png"),
                        cv2.IMREAD_COLOR,
                    )
                    if last_saved is not None:
                        prev_tail_frame = cv2.cvtColor(last_saved, cv2.COLOR_BGR2RGB)
                    cur_idx += chunk_target
                    out_frame_idx += expected_out_count
                    cap.set(cv2.CAP_PROP_POS_FRAMES, cur_idx)
                    pbar.update(chunk_target)
                    continue

                raw_chunk: list[np.ndarray] = []
                for _ in range(chunk_target):
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    raw_chunk.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

                if not raw_chunk:
                    break

                restored_chunk = _process_chunk_stages(
                    raw_chunk, cfg, device, dtype, locker, seed_offset=cur_idx
                )

                # Optional frame interpolation inside scene boundaries.
                seq_to_write, prev_tail_frame = expand_with_interpolation(
                    restored_chunk, prev_tail_frame, interpolator, mult
                )

                for frame_out in seq_to_write:
                    _atomic_write_png(frames_dir / f"frame_{out_frame_idx:08d}.png", frame_out)
                    out_frame_idx += 1

                cur_idx += len(raw_chunk)
                pbar.update(len(raw_chunk))
                del raw_chunk, restored_chunk, seq_to_write
    finally:
        pbar.close()
        cap.release()

    if out_frame_idx == 0:
        raise RuntimeError(f"No frames were produced for {inp}")

    out_fps = meta.fps_float * float(mult)
    print(f"[VideoPipeline] Encoding {out_frame_idx} frame(s) at {out_fps:.2f} fps -> {out}")
    _encode_png_sequence(frames_dir, inp, out, out_fps, meta.has_audio, cfg)

    if not cfg.video.keep_frame_cache:
        shutil.rmtree(cache_root, ignore_errors=True)

    return out
