"""Unified CLI entrypoint for restoring and upscaling images, folders, or videos."""

from __future__ import annotations

import argparse
from pathlib import Path

from media_restorer.config import load_config
from media_restorer.pipeline.image_pipeline import process_image_or_folder
from media_restorer.pipeline.video_pipeline import VIDEO_EXTENSIONS, process_video


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="media-restore",
        description="16 GB ROCm image & video occlusion restorer and super-resolution pipeline.",
    )
    parser.add_argument("--input", "-i", type=Path, required=True, help="Input image, folder, or video file")
    parser.add_argument("--output", "-o", type=Path, required=True, help="Output file or directory")
    parser.add_argument("--config", "-c", type=Path, default=None, help="Path to YAML config (e.g. configs/default.yaml)")
    parser.add_argument("--mask", type=Path, default=None, help="Optional manual binary mask for a single image")
    parser.add_argument("--save-masks", action="store_true", help="Save predicted occlusion masks for inspection")
    parser.add_argument("--no-segment", action="store_true", help="Disable Stage 1 automatic occlusion detection")
    parser.add_argument("--no-inpaint", action="store_true", help="Disable Stage 2 inpainting")
    parser.add_argument("--no-upscale", action="store_true", help="Disable Stage 3 upscaling")
    parser.add_argument("--spandrel-weights", type=Path, default=None, help="Override upscaler with a Spandrel model file")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.no_segment:
        cfg.segmenter.enabled = False
    if args.no_inpaint:
        cfg.inpainter.enabled = False
    if args.no_upscale:
        cfg.upscaler.enabled = False
    if args.spandrel_weights is not None:
        cfg.upscaler.spandrel_weights = str(args.spandrel_weights)

    if args.input.is_file() and args.input.suffix.lower() in VIDEO_EXTENSIONS:
        out = process_video(args.input, args.output, cfg)
        print(f"Saved restored video -> {out}")
    else:
        outs = process_image_or_folder(
            args.input,
            args.output,
            cfg,
            save_masks=args.save_masks,
            external_mask=args.mask,
        )
        print(f"Saved {len(outs)} restored image(s) -> {args.output}")


if __name__ == "__main__":
    main()
