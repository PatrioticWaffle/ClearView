"""Single-image and batch-folder restoration + upscaling pipeline with full pre/post & generative stages."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from media_restorer.config import AppConfig
from media_restorer.data.dataset import IMAGE_EXTENSIONS
from media_restorer.pipeline.generative import (
    ControlNetTileStage,
    FaceDetailerStage,
    SDXLInpaintStage,
)
from media_restorer.pipeline.postprocessing import postprocess_frame
from media_restorer.pipeline.preprocessing import preprocess_frame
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
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # Stage 0: Pre-upscale cleanup (de-interlace + JPEG/macroblock de-artifacting)
        frames.append(preprocess_frame(rgb, cfg.preprocess))

    # Pass 1: Segmentation (or external user-supplied brush mask)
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
            for img in tqdm(frames, desc="Pass 1/5 Segmenting", leave=False):
                masks.append(seg.predict_mask(img))
    else:
        masks = [np.zeros(f.shape[:2], dtype=np.uint8) for f in frames]

    if save_masks:
        mask_dir = output_dir / "masks"
        mask_dir.mkdir(parents=True, exist_ok=True)
        for p, m in zip(input_paths, masks):
            cv2.imwrite(str(mask_dir / f"{p.stem}_mask.png"), m)

    # Pass 2: Inpainting (SDXL-Inpaint or fast FFC-UNet), offloaded before upscaler loads
    if cfg.inpainter.enabled:
        if cfg.inpainter.backend == "sdxl" and cfg.inpainter.sdxl_model_path:
            with SDXLInpaintStage(cfg.inpainter, cfg.runtime, device, dtype) as sdxl:
                for i in tqdm(range(len(frames)), desc="Pass 2/5 SDXL Inpaint", leave=False):
                    frames[i] = sdxl.inpaint_frame(frames[i], masks[i])
        else:
            with InpainterStage(cfg.inpainter, device, dtype) as inp:
                for i in tqdm(range(len(frames)), desc="Pass 2/5 FFC Inpaint", leave=False):
                    frames[i] = inp.inpaint_frame(frames[i], masks[i])

    # Color reference for post-processing: the inpainted frame, not the raw input. The raw input's
    # low frequencies inside masked regions are the mosaic/bar itself, so matching against it would
    # paint the censor blocks back over the restored area.
    color_refs = [f.copy() for f in frames]

    # Pass 3: Tiled Upscaling (Spandrel ESRGAN/SwinIR/HAT/DAT/SPAN or CompactSPANUpscaler)
    if cfg.upscaler.enabled:
        with UpscalerStage(cfg.upscaler, device, dtype) as up:
            for i in tqdm(range(len(frames)), desc="Pass 3/5 Tiled Upscale", leave=False):
                frames[i] = up.upscale_frame(frames[i])

    # Pass 4: Optional Generative Detail Hallucination (ControlNet Tile + creativity slider)
    if cfg.generative.enabled and cfg.generative.creativity > 0.01:
        with ControlNetTileStage(cfg.generative, cfg.runtime, device, dtype) as cn:
            for i in tqdm(range(len(frames)), desc="Pass 4/5 ControlNet Tile", leave=False):
                frames[i] = cn.refine_frame(frames[i])

    # Pass 5: Optional Face / Anatomy Restoration (GFPGAN / CodeFormer / YOLO ADetailer)
    if cfg.face_detailer.enabled:
        with FaceDetailerStage(cfg.face_detailer, device) as fd:
            for i in tqdm(range(len(frames)), desc="Pass 5/5 Face Detailer", leave=False):
                frames[i] = fd.restore_frame(frames[i])

    # Post-processing (Wavelet/Reinhard Color Fix + Optional Organic Film Grain) & Save
    out_paths: list[Path] = []
    for i, p in enumerate(input_paths):
        final_rgb = postprocess_frame(
            frames[i], color_refs[i], cfg.postprocess, frame_seed=cfg.runtime.seed + i, device=device
        )
        out_path = output_dir / f"{p.stem}_restored.png"
        cv2.imwrite(str(out_path), cv2.cvtColor(final_rgb, cv2.COLOR_RGB2BGR))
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
