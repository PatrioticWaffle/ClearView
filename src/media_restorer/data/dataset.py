"""PyTorch datasets for occlusion segmentation/inpainting, super-resolution, and video clips."""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from media_restorer.config import DegradationConfig
from media_restorer.data.degradations import (
    apply_blur_patch,
    apply_codec_and_sensor_degradation,
    apply_mosaic,
    apply_solid_bar,
    synthesize_occlusion_sample,
    synthesize_sr_pair,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def list_images(root: str | Path) -> list[Path]:
    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root_path}")
    files = sorted(
        p for p in root_path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not files:
        raise ValueError(f"No supported images found under {root_path}")
    return files


def _load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _random_crop_and_flip(img: np.ndarray, size: int, rng: random.Random) -> np.ndarray:
    h, w = img.shape[:2]
    if h < size or w < size:
        scale = max(size / h, size / w)
        img = cv2.resize(img, (int(np.ceil(w * scale)), int(np.ceil(h * scale))), interpolation=cv2.INTER_CUBIC)
        h, w = img.shape[:2]
    y1 = rng.randint(0, h - size)
    x1 = rng.randint(0, w - size)
    patch = img[y1 : y1 + size, x1 : x1 + size]
    if rng.random() < 0.5:
        patch = np.ascontiguousarray(patch[:, ::-1])
    return patch


def _to_chw_float(img_rgb: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(img_rgb)).permute(2, 0, 1).float() / 255.0


class OcclusionRestorationDataset(Dataset):
    """Generates on-the-fly (degraded, mask, clean) tensors for Segmenter & Inpainter training."""

    def __init__(
        self,
        root: str | Path,
        cfg: DegradationConfig,
        patch_size: int | None = None,
        seed: int | None = None,
    ) -> None:
        self.files = list_images(root)
        self.cfg = cfg
        self.patch_size = patch_size or cfg.patch_size
        self.seed = seed

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rng = random.Random(self.seed + idx) if self.seed is not None else random.Random()
        img = _load_rgb(self.files[idx])
        clean = _random_crop_and_flip(img, self.patch_size, rng)
        sample = synthesize_occlusion_sample(clean, self.cfg, rng=rng)

        return {
            "degraded": _to_chw_float(sample.degraded_rgb),
            "mask": torch.from_numpy(sample.mask_u8).unsqueeze(0).float() / 255.0,
            "clean": _to_chw_float(sample.clean_rgb),
        }


class SuperResolutionDataset(Dataset):
    """Generates on-the-fly (LR, HR) pairs for training Model C (Compact Upscaler)."""

    def __init__(
        self,
        root: str | Path,
        cfg: DegradationConfig,
        scale: int = 4,
        lr_patch_size: int = 128,
        seed: int | None = None,
    ) -> None:
        self.files = list_images(root)
        self.cfg = cfg
        self.scale = scale
        self.hr_patch_size = lr_patch_size * scale
        self.seed = seed

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rng = random.Random(self.seed + idx) if self.seed is not None else random.Random()
        img = _load_rgb(self.files[idx])
        hr = _random_crop_and_flip(img, self.hr_patch_size, rng)
        lr, hr = synthesize_sr_pair(hr, scale=self.scale, cfg=self.cfg, rng=rng)
        return {
            "lr": _to_chw_float(lr),
            "hr": _to_chw_float(hr),
        }


class VideoClipOcclusionDataset(Dataset):
    """Expects subfolders of sequential frames (e.g., REDS/Vimeo-90K) and applies smooth moving masks."""

    def __init__(
        self,
        root: str | Path,
        cfg: DegradationConfig,
        num_frames: int = 7,
        patch_size: int = 384,
    ) -> None:
        root_path = Path(root)
        self.clips: list[list[Path]] = []
        for subdir in sorted(p for p in root_path.iterdir() if p.is_dir()):
            frames = sorted(
                f for f in subdir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
            )
            if len(frames) >= num_frames:
                self.clips.append(frames)
        if not self.clips:
            raise ValueError(f"No clip folders with >= {num_frames} frames found in {root_path}")
        self.cfg = cfg
        self.num_frames = num_frames
        self.patch_size = patch_size

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rng = random.Random()
        frames_paths = self.clips[idx]
        start = rng.randint(0, len(frames_paths) - self.num_frames)
        raw_frames = [_load_rgb(p) for p in frames_paths[start : start + self.num_frames]]

        # Shared crop & flip across all frames in the clip.
        h, w = raw_frames[0].shape[:2]
        size = self.patch_size
        if h < size or w < size:
            scale = max(size / h, size / w)
            new_wh = (int(np.ceil(w * scale)), int(np.ceil(h * scale)))
            raw_frames = [cv2.resize(f, new_wh, interpolation=cv2.INTER_CUBIC) for f in raw_frames]
            h, w = raw_frames[0].shape[:2]

        y1 = rng.randint(0, h - size)
        x1 = rng.randint(0, w - size)
        flip = rng.random() < 0.5
        clean_seq = [
            np.ascontiguousarray(f[y1 : y1 + size, x1 : x1 + size, :][:, ::-1] if flip else f[y1 : y1 + size, x1 : x1 + size, :])
            for f in raw_frames
        ]

        # Smoothly moving rectangular/elliptical mask across frames.
        occ_type = rng.choice(["mosaic", "bar", "blur"])
        rw = rng.randint(size // 8, size // 3)
        rh = rng.randint(size // 8, size // 3)
        cx = rng.randint(rw // 2, size - rw // 2)
        cy = rng.randint(rh // 2, size - rh // 2)
        vx = rng.uniform(-6.0, 6.0)
        vy = rng.uniform(-6.0, 6.0)
        block = rng.randint(self.cfg.mosaic_min_block, self.cfg.mosaic_max_block)

        degraded_tensors, mask_tensors, clean_tensors = [], [], []
        for t, frame in enumerate(clean_seq):
            cur_cx = int(np.clip(cx + vx * t, rw // 2, size - rw // 2))
            cur_cy = int(np.clip(cy + vy * t, rh // 2, size - rh // 2))
            mask = np.zeros((size, size), dtype=np.uint8)
            mask[cur_cy - rh // 2 : cur_cy + rh // 2, cur_cx - rw // 2 : cur_cx + rw // 2] = 255

            if occ_type == "mosaic":
                occ = apply_mosaic(frame, mask, block_size=block)
            elif occ_type == "bar":
                occ = apply_solid_bar(frame, mask, self.cfg.white_bar_prob, rng)
            else:
                occ = apply_blur_patch(frame, mask, rng)

            deg = apply_codec_and_sensor_degradation(occ, self.cfg, rng)
            degraded_tensors.append(_to_chw_float(deg))
            mask_tensors.append(torch.from_numpy(mask).unsqueeze(0).float() / 255.0)
            clean_tensors.append(_to_chw_float(frame))

        return {
            "degraded": torch.stack(degraded_tensors, dim=0),  # [T, 3, H, W]
            "mask": torch.stack(mask_tensors, dim=0),          # [T, 1, H, W]
            "clean": torch.stack(clean_tensors, dim=0),        # [T, 3, H, W]
        }
