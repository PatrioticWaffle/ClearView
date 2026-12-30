"""Chunked FFmpeg streaming video pipeline with pass-by-pass 16 GB ROCm VRAM offloading.

Streams raw RGB24 frames in fixed-size RAM chunks (default 60 frames), runs:
  Pass 1: Segmenter -> temporal mask union (eliminates frame-to-frame mask flicker) -> unload
  Pass 2: ROI Inpainter -> unload
  Pass 3: Tiled Upscaler -> write directly to FFmpeg encoder stdin -> unload
and muxes the original audio track losslessly (`-c:a copy`).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tqdm import tqdm

from media_restorer.config import AppConfig
from media_restorer.pipeline.stages import InpainterStage, SegmenterStage, UpscalerStage
from media_restorer.utils.device import describe_device, resolve_device, resolve_dtype
from media_restorer.utils.image_ops import temporal_smooth_masks

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".ts"}


@dataclass(frozen=True)
class VideoMetadata:
    width: int
    height: int
    fps_str: str
    frame_count: int | None
    has_audio: bool


def probe_video(path: Path) -> VideoMetadata:
    """Inspect video dimensions, FPS, frame count, and audio presence using ffprobe."""
    if not shutil.which("ffprobe") or not shutil.which("ffmpeg"):
        raise RuntimeError("Both 'ffmpeg' and 'ffprobe' must be installed and on PATH.")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(path),
    ]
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
        frame_count=frame_count,
        has_audio=has_audio,
    )


def _read_chunk(proc: subprocess.Popen, frame_bytes: int, h: int, w: int, max_frames: int) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    assert proc.stdout is not None
    for _ in range(max_frames):
        raw = proc.stdout.read(frame_bytes)
        if len(raw) < frame_bytes:
            break
        frame = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3)).copy()
        frames.append(frame)
    return frames


def process_video(
    input_path: str | Path,
    output_path: str | Path,
    cfg: AppConfig,
) -> Path:
    """Restore and upscale a video file in VRAM-safe streaming chunks."""
    inp = Path(input_path)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    meta = probe_video(inp)
    device = resolve_device(cfg.runtime.device)
    dtype = resolve_dtype(cfg.runtime.dtype, device)
    print(
        f"[VideoPipeline] {inp.name}: {meta.width}x{meta.height} @ {meta.fps_str} fps "
        f"(audio={meta.has_audio}) on {describe_device(device)} ({dtype})"
    )

    # Determine actual upscale factor up front so FFmpeg encoder dimensions are exact.
    if cfg.upscaler.enabled:
        with UpscalerStage(cfg.upscaler, device, dtype) as probe_up:
            scale = probe_up.scale
    else:
        scale = 1

    out_w = meta.width * scale
    out_h = meta.height * scale
    frame_bytes = meta.width * meta.height * 3

    decode_cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(inp),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]

    is_vaapi = cfg.video.codec.endswith("_vaapi")
    encode_cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
    ]
    if is_vaapi:
        encode_cmd += ["-vaapi_device", "/dev/dri/renderD128"]
    encode_cmd += [
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        meta.fps_str,
        "-i",
        "-",
    ]
    if meta.has_audio:
        encode_cmd += ["-i", str(inp), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy"]

    if is_vaapi:
        encode_cmd += [
            "-vf",
            "format=nv12,hwupload",
            "-c:v",
            cfg.video.codec,
            "-qp",
            str(cfg.video.crf),
            str(out),
        ]
    else:
        encode_cmd += [
            "-c:v",
            cfg.video.codec,
            "-crf",
            str(cfg.video.crf),
            "-pix_fmt",
            cfg.video.pix_fmt,
            str(out),
        ]

    decoder = subprocess.Popen(decode_cmd, stdout=subprocess.PIPE)
    encoder = subprocess.Popen(encode_cmd, stdin=subprocess.PIPE)
    assert encoder.stdin is not None

    pbar = tqdm(total=meta.frame_count, desc="Video frames", unit="frame")
    try:
        while True:
            chunk = _read_chunk(decoder, frame_bytes, meta.height, meta.width, cfg.video.chunk_size)
            if not chunk:
                break

            # Pass 1: Detect masks + temporal union smoothing
            if cfg.segmenter.enabled:
                with SegmenterStage(cfg.segmenter, device, dtype) as seg:
                    masks = [seg.predict_mask(f) for f in chunk]
                masks = temporal_smooth_masks(masks, window=cfg.video.temporal_mask_window)
            else:
                masks = [np.zeros((meta.height, meta.width), dtype=np.uint8) for _ in chunk]

            # Pass 2: ROI Inpainting (only frames with non-empty masks do GPU work)
            if cfg.inpainter.enabled:
                with InpainterStage(cfg.inpainter, device, dtype) as inp_stage:
                    for i in range(len(chunk)):
                        if masks[i].any():
                            chunk[i] = inp_stage.inpaint_frame(chunk[i], masks[i])

            # Pass 3: Tiled Upscaling & direct pipe write
            if cfg.upscaler.enabled:
                with UpscalerStage(cfg.upscaler, device, dtype) as up_stage:
                    for frame in chunk:
                        up_frame = up_stage.upscale_frame(frame)
                        encoder.stdin.write(np.ascontiguousarray(up_frame).tobytes())
                        pbar.update(1)
            else:
                for frame in chunk:
                    encoder.stdin.write(np.ascontiguousarray(frame).tobytes())
                    pbar.update(1)

            del chunk, masks
    finally:
        pbar.close()
        if encoder.stdin:
            encoder.stdin.close()
        if decoder.stdout:
            decoder.stdout.close()
        dec_rc = decoder.wait()
        enc_rc = encoder.wait()

    if dec_rc != 0:
        raise RuntimeError(f"FFmpeg decoder exited with code {dec_rc}")
    if enc_rc != 0:
        raise RuntimeError(f"FFmpeg encoder exited with code {enc_rc}")
    return out
