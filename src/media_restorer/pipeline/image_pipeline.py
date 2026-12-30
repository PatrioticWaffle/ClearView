"""Single-image and batch-folder restoration + upscaling pipeline."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from media_restorer.config import AppConfig
from media_restorer.data.dataset import IMAGE_EXTENSIONS
from media_restorer.pipeline.stages import InpainterStage, SegmenterStage, UpscalerStage
from media_restorer.utils.device import describe_device, resolve_device, resolve_dtype


def process_image_files(
    input_paths: list[Path],
    output_dir: Path,
    cfg: AppConfig,
    save_masks: bool = False,
    external_mask_path: Path | None = None,
) -> list[Path]:
    """Process one or more images using strict pass-by-pass GPU offloading."""
    device = resolve_device(cfg.runtime.device)
    dtype = resolve_dtype(cfg.runtime.dtype, device)
    print(f"[ImagePipeline] Running on {describe_device(device)} (dtype={dtype})")

    output_dir.mkdir(parents=True, exist_ok=True)
    frames: list[np.ndarray] = []
    for p in input_paths:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Could not read image: {p}")
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    # Pass 1: Segmentation (or external user-supplied mask for a single image)
    if external_mask_path is not None:
        if len(input_paths) != 1:
            raise ValueError("external_mask_path can only be used with a single input image.")
        m = cv2.imread(str(external_mask_path), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise RuntimeError(f"Could not read external mask: {external_mask_path}")
        masks = [((m > 127).astype(np.uint8) * 255)]
    elif cfg.segmenter.enabled:
        masks = []
        with SegmenterStage(cfg.segmenter, device, dtype) as seg:
            for img in tqdm(frames, desc="Pass 1/3 Segmenting", leave=False):
                masks.append(seg.predict_mask(img))
    else:
        masks = [np.zeros(f.shape[:2], dtype=np.uint8) for f in frames]

    if save_masks:
        mask_dir = output_dir / "masks"
        mask_dir.mkdir(parents=True, exist_ok=True)
        for p, m in zip(input_paths, masks):
            cv2.imwrite(str(mask_dir / f"{p.stem}_mask.png"), m)

    # Pass 2: ROI Inpainting
    if cfg.inpainter.enabled:
        with InpainterStage(cfg.inpainter, device, dtype) as inp:
            for i in tqdm(range(len(frames)), desc="Pass 2/3 Inpainting", leave=False):
                frames[i] = inp.inpaint_frame(frames[i], masks[i])

    # Pass 3: Tiled Upscaling
    out_paths: list[Path] = []
    with UpscalerStage(cfg.upscaler, device, dtype) as up:
        for i, p in enumerate(tqdm(input_paths, desc="Pass 3/3 Upscaling", leave=False)):
            restored = up.upscale_frame(frames[i]) if cfg.upscaler.enabled else frames[i]
            out_path = output_dir / f"{p.stem}_restored.png"
            cv2.imwrite(str(out_path), cv2.cvtColor(restored, cv2.COLOR_RGB2BGR))
            out_paths.append(out_path)

    return out_paths


def process_image_or_folder(
    input_path: str | Path,
    output_path: str | Path,
    cfg: AppConfig,
    save_masks: bool = False,
    external_mask: str | Path | None = None,
) -> list[Path]:
    """Handle either a single image file or a directory of images."""
    inp = Path(input_path)
    out = Path(output_path)

    if inp.is_dir():
        files = sorted(p for p in inp.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if not files:
            raise ValueError(f"No supported images found in {inp}")
        return process_image_files(files, out, cfg, save_masks=save_masks)

    # Single file: output_path can be a target filename or directory.
    if out.suffix.lower() in IMAGE_EXTENSIONS:
        out.parent.mkdir(parents=True, exist_ok=True)
        written = process_image_files(
            [inp],
            out.parent,
            cfg,
            save_masks=save_masks,
            external_mask_path=Path(external_mask) if external_mask else None,
        )
        if written[0] != out:
            written[0].replace(out)
        return [out]

    return process_image_files(
        [inp],
        out,
        cfg,
        save_masks=save_masks,
        external_mask_path=Path(external_mask) if external_mask else None,
    )
