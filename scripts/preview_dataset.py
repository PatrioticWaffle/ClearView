#!/usr/bin/env python3
"""Generate visual side-by-side triplet previews (degraded | mask | clean) to audit synthetic data."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from media_restorer.config import load_config
from media_restorer.data.dataset import _load_rgb, _random_crop_and_flip, list_images
from media_restorer.data.degradations import synthesize_occlusion_sample


def main() -> None:
    parser = argparse.ArgumentParser(description="Export synthetic (degraded | mask | clean) preview strips.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory of clean HR images")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/dataset_preview"))
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--count", type=int, default=12, help="Number of preview triplets to generate")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config(args.config if args.config.exists() else None)
    files = list_images(args.input_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    for i in range(args.count):
        src_path = files[i % len(files)]
        clean_full = _load_rgb(src_path)
        clean = _random_crop_and_flip(clean_full, cfg.degradation.patch_size, rng)
        sample = synthesize_occlusion_sample(clean, cfg.degradation, rng=rng)

        mask_rgb = np.repeat(sample.mask_u8[..., None], 3, axis=2)
        strip = np.concatenate([sample.degraded_rgb, mask_rgb, sample.clean_rgb], axis=1)
        out_file = args.output_dir / f"{i:03d}_{sample.occlusion_type}_{src_path.stem}.png"
        cv2.imwrite(str(out_file), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))

    print(f"Wrote {args.count} preview strips to {args.output_dir}")


if __name__ == "__main__":
    main()
