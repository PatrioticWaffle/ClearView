"""Typed configuration dataclasses and YAML loader for ClearView."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class RuntimeConfig:
    device: str = "auto"
    dtype: str = "bfloat16"
    num_workers: int = 4
    seed: int = 42
    offline_only: bool = True         # Never phone home; load local weights only when true
    offload_between_stages: bool = True


@dataclass
class PreprocessConfig:
    deinterlace: bool = False         # Remove interlaced scanlines (bob/yadif style)
    deartifact_strength: float = 0.0  # 0.0 = off, 0.1..1.0 = edge-preserving JPEG/macroblock cleanup


@dataclass
class PostprocessConfig:
    color_fix: str = "wavelet"        # "none" | "wavelet" | "reinhard"
    grain_strength: float = 0.0       # 0.0 = off, 0.02..0.15 = subtle organic film grain
    grain_size: float = 1.0           # 1.0 = fine 1px grain, 1.5..2.5 = 35mm-style grain


@dataclass
class SegmenterConfig:
    enabled: bool = True
    # "clearview" = the trainable FrequencyAwareSegmenter below; "kitsumed" (2D/anime bars + mosaics),
    # "lada" or "lada-fast" (live-action mosaics) = pretrained YOLO-seg ONNX detectors in checkpoints/detectors.
    backend: str = "clearview"
    detector_onnx: str | None = None  # override the backend's default ONNX path
    detector_conf: float = 0.35
    weights: str | None = None
    base_channels: int = 32
    input_size: int = 512
    threshold: float = 0.45
    dilate_px: int = 8
    min_area_px: int = 64


@dataclass
class InpainterConfig:
    enabled: bool = True
    backend: str = "ffc"              # "ffc" | "lama" | "sdxl" | "propainter"
    weights: str | None = None
    lama_weights: str | None = None   # big-LaMa safetensors (scripts/download_models.py) for backend "lama"
    sdxl_model_path: str | None = None  # Local HF folder or single-file checkpoint for SDXL-Inpaint
    propainter_root: str | None = None  # Optional local ProPainter checkout for video inpainting
    prompt: str = "high quality, detailed, natural texture, sharp focus"
    negative_prompt: str = "blurry, mosaic, censored, artifacts, distorted"
    steps: int = 20
    guidance_scale: float = 6.5
    base_channels: int = 48
    num_ffc_blocks: int = 6
    onnx_safe: bool = True
    roi_size: int = 512
    roi_pad: int = 96
    feather_px: int = 15
    preserve_mosaic_hint: bool = True


@dataclass
class UpscalerConfig:
    enabled: bool = True
    scale: int = 4
    weights: str | None = None
    spandrel_weights: str | None = None  # ESRGAN, SwinIR, HAT, DAT, SPAN (.pth / .safetensors)
    num_channels: int = 48
    num_blocks: int = 6
    tile_size: int = 512
    tile_overlap: int = 32


@dataclass
class GenerativeRefineConfig:
    enabled: bool = False
    creativity: float = 0.25          # Denoise slider: 0.1-0.2 faithful, 0.4-0.6 generative textures
    base_model_path: str | None = None
    controlnet_tile_path: str | None = None
    prompt: str = "masterpiece, ultra detailed texture, crisp focus, natural lighting"
    negative_prompt: str = "blurry, plastic skin, artifacts, oversaturated, jpeg noise"
    steps: int = 18
    guidance_scale: float = 5.5
    controlnet_scale: float = 0.75
    tile_size: int = 768
    tile_overlap: int = 64


@dataclass
class FaceDetailerConfig:
    enabled: bool = False
    backend: str = "auto"             # "auto" | "codeformer" | "gfpgan" | "yolo_crop"
    fidelity_weight: float = 0.7      # 0.0 = max restoration, 1.0 = max original identity fidelity
    codeformer_weights: str | None = None
    gfpgan_weights: str | None = None
    yolo_weights: str | None = None   # YOLO face/hand detector .pt (ADetailer-style)
    yolo_conf: float = 0.35
    crop_size: int = 512
    crop_pad: int = 48


@dataclass
class TemporalConfig:
    scene_detection: bool = True
    scene_threshold: float = 27.0     # PySceneDetect ContentDetector threshold (or histogram fallback)
    temporal_lock: bool = False       # Bidirectional optical-flow temporal texture lock
    temporal_blend: float = 0.35      # 0.0 = off, 0.2..0.5 = strength of warped previous frame lock
    flow_occlusion_thresh: float = 2.5


@dataclass
class InterpolationConfig:
    enabled: bool = False
    multiplier: int = 2               # 2 = 24->48 or 30->60 fps
    backend: str = "auto"             # "auto" (RIFE if weights provided else DIS optical flow) | "rife" | "flow"
    rife_weights: str | None = None   # Optional RIFE ONNX/TorchScript weights


@dataclass
class VideoConfig:
    chunk_size: int = 60
    temporal_mask_window: int = 3
    crf: int = 18
    codec: str = "libx264"
    pix_fmt: str = "yuv420p"
    crash_recovery: bool = True       # Persist restored frames as PNGs on disk so crashes resume cleanly
    work_dir: str = "outputs/work_cache"
    keep_frame_cache: bool = False


@dataclass
class DegradationConfig:
    domain: str = "hybrid"
    patch_size: int = 512
    mosaic_prob: float = 0.45
    bar_prob: float = 0.25
    blur_patch_prob: float = 0.15
    clean_negative_prob: float = 0.15
    mosaic_min_block: int = 6
    mosaic_max_block: int = 24
    white_bar_prob: float = 0.35
    jpeg_prob: float = 0.70
    jpeg_quality_min: int = 40
    jpeg_quality_max: int = 92
    chroma_subsample_prob: float = 0.40
    ringing_prob: float = 0.30
    noise_prob: float = 0.50


@dataclass
class SegmenterTrainConfig:
    epochs: int = 40
    batch_size: int = 16
    grad_accum: int = 1
    lr: float = 3e-4
    save_every: int = 5


@dataclass
class InpainterTrainConfig:
    epochs: int = 80
    batch_size: int = 6
    grad_accum: int = 4
    lr_g: float = 2e-4
    lr_d: float = 1e-4
    gan_weight: float = 0.05
    lpips_weight: float = 0.2
    save_every: int = 5


@dataclass
class UpscalerTrainConfig:
    psnr_epochs: int = 30
    gan_epochs: int = 30
    lr_patch_size: int = 128
    batch_size: int = 8
    grad_accum: int = 2
    lr_g: float = 2e-4
    lr_d: float = 1e-4
    save_every: int = 5


@dataclass
class TrainingConfig:
    segmenter: SegmenterTrainConfig = field(default_factory=SegmenterTrainConfig)
    inpainter: InpainterTrainConfig = field(default_factory=InpainterTrainConfig)
    upscaler: UpscalerTrainConfig = field(default_factory=UpscalerTrainConfig)


@dataclass
class AppConfig:
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    postprocess: PostprocessConfig = field(default_factory=PostprocessConfig)
    segmenter: SegmenterConfig = field(default_factory=SegmenterConfig)
    inpainter: InpainterConfig = field(default_factory=InpainterConfig)
    upscaler: UpscalerConfig = field(default_factory=UpscalerConfig)
    generative: GenerativeRefineConfig = field(default_factory=GenerativeRefineConfig)
    face_detailer: FaceDetailerConfig = field(default_factory=FaceDetailerConfig)
    temporal: TemporalConfig = field(default_factory=TemporalConfig)
    interpolation: InterpolationConfig = field(default_factory=InterpolationConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    degradation: DegradationConfig = field(default_factory=DegradationConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


def _merge_dataclass(cls: type, data: dict[str, Any] | None):
    if not data:
        return cls()
    valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
    return cls(**valid)


def default_config_path(fallback: str | Path | None = None) -> Path | None:
    """Config to use when none is passed: $CLEARVIEW_CONFIG if set, else ``fallback``.

    scripts/setup.sh writes CLEARVIEW_CONFIG into .clearview-env so each machine picks its own
    hardware preset (plus downloaded model paths) without passing --config every time.
    """
    env = os.environ.get("CLEARVIEW_CONFIG")
    if env:
        return Path(env)
    return Path(fallback) if fallback is not None else None


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load an AppConfig from YAML, falling back to defaults for omitted keys."""
    if path is None:
        return AppConfig()
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    train_raw = raw.get("training") or {}
    return AppConfig(
        runtime=_merge_dataclass(RuntimeConfig, raw.get("runtime")),
        preprocess=_merge_dataclass(PreprocessConfig, raw.get("preprocess")),
        postprocess=_merge_dataclass(PostprocessConfig, raw.get("postprocess")),
        segmenter=_merge_dataclass(SegmenterConfig, raw.get("segmenter")),
        inpainter=_merge_dataclass(InpainterConfig, raw.get("inpainter")),
        upscaler=_merge_dataclass(UpscalerConfig, raw.get("upscaler")),
        generative=_merge_dataclass(GenerativeRefineConfig, raw.get("generative")),
        face_detailer=_merge_dataclass(FaceDetailerConfig, raw.get("face_detailer")),
        temporal=_merge_dataclass(TemporalConfig, raw.get("temporal")),
        interpolation=_merge_dataclass(InterpolationConfig, raw.get("interpolation")),
        video=_merge_dataclass(VideoConfig, raw.get("video")),
        degradation=_merge_dataclass(DegradationConfig, raw.get("degradation")),
        training=TrainingConfig(
            segmenter=_merge_dataclass(SegmenterTrainConfig, train_raw.get("segmenter")),
            inpainter=_merge_dataclass(InpainterTrainConfig, train_raw.get("inpainter")),
            upscaler=_merge_dataclass(UpscalerTrainConfig, train_raw.get("upscaler")),
        ),
    )
