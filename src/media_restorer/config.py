"""Typed configuration dataclasses and YAML loader."""

from __future__ import annotations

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


@dataclass
class SegmenterConfig:
    enabled: bool = True
    weights: str | None = None
    base_channels: int = 32
    input_size: int = 512
    threshold: float = 0.45
    dilate_px: int = 8
    min_area_px: int = 64


@dataclass
class InpainterConfig:
    enabled: bool = True
    weights: str | None = None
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
    spandrel_weights: str | None = None
    num_channels: int = 48
    num_blocks: int = 6
    tile_size: int = 512
    tile_overlap: int = 32


@dataclass
class VideoConfig:
    chunk_size: int = 60
    temporal_mask_window: int = 3
    crf: int = 18
    codec: str = "libx264"
    pix_fmt: str = "yuv420p"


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
    segmenter: SegmenterConfig = field(default_factory=SegmenterConfig)
    inpainter: InpainterConfig = field(default_factory=InpainterConfig)
    upscaler: UpscalerConfig = field(default_factory=UpscalerConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    degradation: DegradationConfig = field(default_factory=DegradationConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


def _merge_dataclass(cls: type, data: dict[str, Any] | None):
    if not data:
        return cls()
    valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
    return cls(**valid)


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load an AppConfig from YAML, falling back to defaults for omitted keys."""
    if path is None:
        return AppConfig()
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    train_raw = raw.get("training") or {}
    return AppConfig(
        runtime=_merge_dataclass(RuntimeConfig, raw.get("runtime")),
        segmenter=_merge_dataclass(SegmenterConfig, raw.get("segmenter")),
        inpainter=_merge_dataclass(InpainterConfig, raw.get("inpainter")),
        upscaler=_merge_dataclass(UpscalerConfig, raw.get("upscaler")),
        video=_merge_dataclass(VideoConfig, raw.get("video")),
        degradation=_merge_dataclass(DegradationConfig, raw.get("degradation")),
        training=TrainingConfig(
            segmenter=_merge_dataclass(SegmenterTrainConfig, train_raw.get("segmenter")),
            inpainter=_merge_dataclass(InpainterTrainConfig, train_raw.get("inpainter")),
            upscaler=_merge_dataclass(UpscalerTrainConfig, train_raw.get("upscaler")),
        ),
    )
