"""Unified CLI entrypoint for restoring and upscaling images, folders, or videos."""

from __future__ import annotations

import argparse
from pathlib import Path

from media_restorer.config import default_config_path, load_config
from media_restorer.pipeline.image_pipeline import process_image_or_folder
from media_restorer.pipeline.video_pipeline import VIDEO_EXTENSIONS, process_video
from media_restorer.url_input import download, is_url


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="media-restore",
        description="ClearView: ROCm image & video occlusion restorer, generative refiner, and upscaler.",
    )
    parser.add_argument(
        "--input", "-i", required=True,
        help="Input image, folder, video file, or video page link (downloaded with yt-dlp)",
    )
    parser.add_argument("--output", "-o", type=Path, required=True, help="Output file or directory")
    parser.add_argument(
        "--config",
        "-c",
        type=Path,
        default=default_config_path(),
        help="Path to YAML config (default: $CLEARVIEW_CONFIG, set per machine by scripts/setup.sh)",
    )
    parser.add_argument("--mask", type=Path, default=None, help="Optional manual binary mask for a single image")
    parser.add_argument("--save-masks", action="store_true", help="Save predicted occlusion masks for inspection")
    parser.add_argument("--no-segment", action="store_true", help="Disable automatic occlusion detection")
    parser.add_argument(
        "--detector",
        choices=["clearview", "kitsumed", "lada", "lada-fast"],
        default=None,
        help="Censor detector: kitsumed (anime bars + mosaics), lada / lada-fast (live-action mosaics), "
        "clearview (the trainable built-in model)",
    )
    parser.add_argument("--no-inpaint", action="store_true", help="Disable inpainting")
    parser.add_argument("--no-upscale", action="store_true", help="Disable upscaling")
    parser.add_argument("--spandrel-weights", type=Path, default=None, help="Spandrel model (ESRGAN/SwinIR/HAT/DAT/SPAN)")
    parser.add_argument("--inpaint-backend", choices=["ffc", "lama", "sdxl", "propainter"], default=None)
    parser.add_argument("--creativity", type=float, default=None, help="ControlNet Tile denoise (0.1-0.6); enables pass")
    parser.add_argument("--deinterlace", action="store_true", help="Enable pre-upscale de-interlacing")
    parser.add_argument("--deartifact", type=float, default=None, help="Pre-upscale JPEG/macroblock cleanup (0.0-1.0)")
    parser.add_argument("--color-fix", choices=["none", "wavelet", "reinhard"], default=None)
    parser.add_argument("--grain", type=float, default=None, help="Post-upscale organic film grain (0.0-0.2)")
    parser.add_argument("--temporal-lock", action="store_true", help="Enable optical-flow temporal texture lock")
    parser.add_argument("--interpolate", type=int, default=None, help="Frame interpolation multiplier (e.g. 2 for 2x FPS)")
    parser.add_argument("--face-restore", action="store_true", help="Enable GFPGAN/YOLO face & detail restoration")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.no_segment:
        cfg.segmenter.enabled = False
    if args.detector is not None:
        cfg.segmenter.backend = args.detector
    if args.no_inpaint:
        cfg.inpainter.enabled = False
    if args.no_upscale:
        cfg.upscaler.enabled = False
    if args.spandrel_weights is not None:
        cfg.upscaler.spandrel_weights = str(args.spandrel_weights)
    if args.inpaint_backend is not None:
        cfg.inpainter.backend = args.inpaint_backend
    if args.creativity is not None:
        cfg.generative.enabled = args.creativity > 0.01
        cfg.generative.creativity = args.creativity
    if args.deinterlace:
        cfg.preprocess.deinterlace = True
    if args.deartifact is not None:
        cfg.preprocess.deartifact_strength = args.deartifact
    if args.color_fix is not None:
        cfg.postprocess.color_fix = args.color_fix
    if args.grain is not None:
        cfg.postprocess.grain_strength = args.grain
    if args.temporal_lock:
        cfg.temporal.temporal_lock = True
    if args.interpolate is not None and args.interpolate > 1:
        cfg.interpolation.enabled = True
        cfg.interpolation.multiplier = args.interpolate
    if args.face_restore:
        cfg.face_detailer.enabled = True

    if is_url(args.input):
        print(f"Downloading {args.input} with yt-dlp...")
        input_path = download(args.input)
        print(f"Downloaded -> {input_path}")
    else:
        input_path = Path(args.input)

    if input_path.is_file() and input_path.suffix.lower() in VIDEO_EXTENSIONS:
        out = process_video(input_path, args.output, cfg)
        print(f"Saved restored video -> {out}")
    else:
        outs = process_image_or_folder(
            input_path,
            args.output,
            cfg,
            save_masks=args.save_masks,
            external_mask=args.mask,
        )
        print(f"Saved {len(outs)} restored image(s) -> {args.output}")


if __name__ == "__main__":
    main()
