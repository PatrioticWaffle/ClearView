"""Image & video frame utilities: ROI cropping, feather blending, tiling, temporal smoothing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np


@dataclass(frozen=True)
class ROIBox:
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1


def postprocess_mask(
    prob_map: np.ndarray,
    threshold: float = 0.45,
    dilate_px: int = 8,
    min_area_px: int = 64,
) -> np.ndarray:
    """Convert probability map [0, 1] into a clean uint8 binary mask {0, 255}."""
    binary = (prob_map >= threshold).astype(np.uint8) * 255

    # Remove tiny isolated false-positive specks.
    if min_area_px > 0:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        cleaned = np.zeros_like(binary)
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= min_area_px:
                cleaned[labels == lbl] = 255
        binary = cleaned

    if dilate_px > 0 and binary.any():
        k = dilate_px * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        binary = cv2.dilate(binary, kernel, iterations=1)

    return binary


def temporal_smooth_masks(masks: list[np.ndarray], window: int = 3) -> list[np.ndarray]:
    """Union masks across a sliding temporal window to stop detection flicker in video."""
    if window <= 1 or len(masks) <= 1:
        return masks
    radius = window // 2
    n = len(masks)
    smoothed: list[np.ndarray] = []
    for i in range(n):
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        merged = np.zeros_like(masks[i])
        for j in range(lo, hi):
            merged = np.maximum(merged, masks[j])
        smoothed.append(merged)
    return smoothed


def extract_roi_components(
    frame_rgb: np.ndarray,
    mask_u8: np.ndarray,
    pad: int = 96,
    roi_size: int = 512,
    merge_distance: int = 64,
) -> list[tuple[np.ndarray, np.ndarray, ROIBox]]:
    """Find connected masked regions (merging nearby ones) and extract square context crops."""
    if not mask_u8.any():
        return []

    # Optionally merge nearby components so overlapping bars/mosaics share one context window.
    grouped = mask_u8
    if merge_distance > 0:
        k = merge_distance | 1
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        grouped = cv2.dilate(mask_u8, kernel, iterations=1)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
    h, w = frame_rgb.shape[:2]
    rois: list[tuple[np.ndarray, np.ndarray, ROIBox]] = []

    for lbl in range(1, num_labels):
        rx = int(stats[lbl, cv2.CC_STAT_LEFT])
        ry = int(stats[lbl, cv2.CC_STAT_TOP])
        rw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        rh = int(stats[lbl, cv2.CC_STAT_HEIGHT])

        # Expand into a padded square clamped to frame boundaries.
        side = max(rw, rh) + 2 * pad
        cx = rx + rw // 2
        cy = ry + rh // 2
        half = side // 2

        x1 = max(0, cx - half)
        y1 = max(0, cy - half)
        x2 = min(w, x1 + side)
        y2 = min(h, y1 + side)
        x1 = max(0, x2 - side)
        y1 = max(0, y2 - side)

        box = ROIBox(x1=x1, y1=y1, x2=x2, y2=y2)
        crop_img = cv2.resize(
            frame_rgb[y1:y2, x1:x2],
            (roi_size, roi_size),
            interpolation=cv2.INTER_AREA if (box.width > roi_size or box.height > roi_size) else cv2.INTER_CUBIC,
        )
        crop_mask = cv2.resize(
            mask_u8[y1:y2, x1:x2],
            (roi_size, roi_size),
            interpolation=cv2.INTER_NEAREST,
        )
        rois.append((crop_img, crop_mask, box))

    return rois


def feather_composite_roi(
    frame_rgb: np.ndarray,
    restored_crop_rgb: np.ndarray,
    mask_u8: np.ndarray,
    box: ROIBox,
    feather_px: int = 15,
) -> np.ndarray:
    """Composite a restored ROI crop back into the full frame using a feathered alpha mask."""
    restored = cv2.resize(
        restored_crop_rgb,
        (box.width, box.height),
        interpolation=cv2.INTER_CUBIC,
    )
    sub_mask = (mask_u8[box.y1:box.y2, box.x1:box.x2].astype(np.float32) / 255.0)
    if feather_px > 0:
        k = feather_px | 1
        sub_mask = cv2.GaussianBlur(sub_mask, (k, k), 0)
    alpha = np.clip(sub_mask, 0.0, 1.0)[..., None]

    out = frame_rgb.copy()
    orig_patch = frame_rgb[box.y1:box.y2, box.x1:box.x2].astype(np.float32)
    blended = restored.astype(np.float32) * alpha + orig_patch * (1.0 - alpha)
    out[box.y1:box.y2, box.x1:box.x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def compute_tile_coords(length: int, tile_size: int, overlap: int) -> list[tuple[int, int]]:
    """Compute 1D tile intervals [start, end) covering [0, length) with guaranteed overlap."""
    if length <= tile_size:
        return [(0, length)]
    step = max(1, tile_size - overlap)
    coords: list[tuple[int, int]] = []
    pos = 0
    while pos < length:
        end = min(pos + tile_size, length)
        start = max(0, end - tile_size)
        coords.append((start, end))
        if end == length:
            break
        pos += step
    return coords


def make_tile_weight(h: int, w: int, overlap: int) -> np.ndarray:
    """Create a 2D linear ramp weight map to eliminate visible seams between tiles."""
    if overlap <= 0:
        return np.ones((h, w), dtype=np.float32)
    wy = np.ones(h, dtype=np.float32)
    wx = np.ones(w, dtype=np.float32)
    ramp_y = min(overlap, h // 2)
    ramp_x = min(overlap, w // 2)
    if ramp_y > 0:
        lin = np.linspace(0.05, 1.0, ramp_y, dtype=np.float32)
        wy[:ramp_y] = lin
        wy[-ramp_y:] = lin[::-1]
    if ramp_x > 0:
        lin = np.linspace(0.05, 1.0, ramp_x, dtype=np.float32)
        wx[:ramp_x] = lin
        wx[-ramp_x:] = lin[::-1]
    return np.outer(wy, wx)


def run_tiled_rgb(
    img_rgb: np.ndarray,
    fn: Callable[[np.ndarray], np.ndarray],
    scale: int,
    tile_size: int = 512,
    overlap: int = 32,
) -> np.ndarray:
    """Run an RGB->RGB upscaling callback over overlapping tiles with feathered blending."""
    h, w = img_rgb.shape[:2]
    out_h, out_w = h * scale, w * scale
    acc = np.zeros((out_h, out_w, 3), dtype=np.float32)
    w_acc = np.zeros((out_h, out_w, 1), dtype=np.float32)

    ys = compute_tile_coords(h, tile_size, overlap)
    xs = compute_tile_coords(w, tile_size, overlap)

    for y1, y2 in ys:
        for x1, x2 in xs:
            tile_in = img_rgb[y1:y2, x1:x2]
            tile_out = fn(tile_in).astype(np.float32)
            th, tw = tile_out.shape[:2]
            weight = make_tile_weight(th, tw, overlap * scale)[..., None]

            oy1, oy2 = y1 * scale, y2 * scale
            ox1, ox2 = x1 * scale, x2 * scale
            acc[oy1:oy2, ox1:ox2] += tile_out * weight
            w_acc[oy1:oy2, ox1:ox2] += weight

    return np.clip(acc / np.maximum(w_acc, 1e-6), 0, 255).astype(np.uint8)
