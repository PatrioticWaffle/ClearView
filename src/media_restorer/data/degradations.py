"""On-the-fly synthetic occlusion and SR degradation pipeline for 2D animations & real images.

Key design choices:
1. Occlusions (mosaic grids with random phase offsets, black/white/colored bars, blur patches)
   are applied BEFORE compression/codec degradation, matching real-world media where videos and
   images are re-encoded after censorship is applied.
2. Includes hard negatives (clean images with zero mask) so the segmenter avoids false positives
   on pixel art, screentones, bokeh, or grid patterns.
3. Supports hybrid 2D animation (YUV420 chroma bleed, sharpening ringing halos, flat-band
   quantization) and photographic (anisotropic blur, sensor noise, JPEG) degradations.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import cv2
import numpy as np

from media_restorer.config import DegradationConfig


@dataclass
class SyntheticSample:
    """One generated training triplet."""
    degraded_rgb: np.ndarray     # uint8 [H, W, 3]
    mask_u8: np.ndarray          # uint8 [H, W] in {0, 255}
    clean_rgb: np.ndarray        # uint8 [H, W, 3]
    occlusion_type: str          # "mosaic" | "bar" | "blur" | "clean"


def _random_region_mask(h: int, w: int, rng: random.Random) -> np.ndarray:
    """Generate a random organic, rectangular, or multi-bar occlusion region mask in {0, 255}."""
    mask = np.zeros((h, w), dtype=np.uint8)
    shape_type = rng.choice(["rect", "rotated_bars", "ellipse", "polygon"])

    if shape_type == "rect":
        rw = rng.randint(max(24, w // 10), max(32, w // 2))
        rh = rng.randint(max(24, h // 10), max(32, h // 2))
        x1 = rng.randint(0, max(0, w - rw))
        y1 = rng.randint(0, max(0, h - rh))
        mask[y1 : y1 + rh, x1 : x1 + rw] = 255

    elif shape_type == "rotated_bars":
        # 1 to 4 thin/medium bars (common in 2D animation/comic censorship)
        num_bars = rng.randint(1, 4)
        cx = rng.randint(w // 4, 3 * w // 4)
        cy = rng.randint(h // 4, 3 * h // 4)
        angle = rng.uniform(-75.0, 75.0)
        for idx in range(num_bars):
            bw = rng.randint(max(24, w // 8), max(40, w // 2))
            bh = rng.randint(max(8, h // 45), max(16, h // 14))
            offset_y = (idx - (num_bars - 1) / 2.0) * (bh * rng.uniform(1.6, 2.8))
            rect = ((cx + rng.uniform(-12, 12), cy + offset_y), (bw, bh), angle)
            box = cv2.boxPoints(rect).astype(np.int32)
            cv2.fillPoly(mask, [box], 255)

    elif shape_type == "ellipse":
        cx = rng.randint(w // 5, 4 * w // 5)
        cy = rng.randint(h // 5, 4 * h // 5)
        ax = rng.randint(max(16, w // 14), max(24, w // 4))
        ay = rng.randint(max(16, h // 14), max(24, h // 4))
        angle = rng.uniform(0, 180)
        cv2.ellipse(mask, (cx, cy), (ax, ay), angle, 0, 360, 255, -1)

    else:  # Irregular polygon / brush cluster
        cx = rng.randint(w // 4, 3 * w // 4)
        cy = rng.randint(h // 4, 3 * h // 4)
        num_pts = rng.randint(5, 9)
        angles = sorted(rng.uniform(0, 2 * np.pi) for _ in range(num_pts))
        radius_x = rng.randint(max(20, w // 12), max(32, w // 4))
        radius_y = rng.randint(max(20, h // 12), max(32, h // 4))
        pts = []
        for a in angles:
            r_scale = rng.uniform(0.65, 1.15)
            px = int(np.clip(cx + np.cos(a) * radius_x * r_scale, 0, w - 1))
            py = int(np.clip(cy + np.sin(a) * radius_y * r_scale, 0, h - 1))
            pts.append([px, py])
        cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], 255)

    return mask


def apply_mosaic(
    img_rgb: np.ndarray,
    mask_u8: np.ndarray,
    block_size: int,
    phase_x: int = 0,
    phase_y: int = 0,
) -> np.ndarray:
    """Apply phase-shifted mosaic pixelation strictly inside mask_u8."""
    h, w = img_rgb.shape[:2]
    b = max(2, block_size)
    # Pad image by phase offset so mosaic grid origin isn't fixed at (0, 0).
    px = phase_x % b
    py = phase_y % b
    padded = cv2.copyMakeBorder(img_rgb, py, b, px, b, borderType=cv2.BORDER_REFLECT_101)
    ph, pw = padded.shape[:2]
    small = cv2.resize(padded, (max(1, pw // b), max(1, ph // b)), interpolation=cv2.INTER_AREA)
    mosaic_full = cv2.resize(small, (pw, ph), interpolation=cv2.INTER_NEAREST)
    mosaic = mosaic_full[py : py + h, px : px + w]

    out = img_rgb.copy()
    region = mask_u8 > 127
    out[region] = mosaic[region]
    return out


def apply_solid_bar(
    img_rgb: np.ndarray,
    mask_u8: np.ndarray,
    white_bar_prob: float,
    rng: random.Random,
) -> np.ndarray:
    """Fill masked region with black, white (common in 2D), or flat/soft-glow color."""
    out = img_rgb.copy()
    r = rng.random()
    if r < white_bar_prob:
        # Bright white or slight off-white beam/bar common in 2D animation
        val = rng.randint(238, 255)
        color = np.array([val, val, val], dtype=np.uint8)
        # Optional soft light-beam edge feathering
        if rng.random() < 0.45:
            alpha = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (15, 15), 0)[..., None]
            blended = color.astype(np.float32) * alpha + out.astype(np.float32) * (1.0 - alpha)
            return np.clip(blended, 0, 255).astype(np.uint8)
    elif r < 0.90:
        # Classic dark/black bar
        val = rng.randint(0, 20)
        color = np.array([val, val, val], dtype=np.uint8)
    else:
        # Solid arbitrary color block
        color = np.array([rng.randint(0, 255) for _ in range(3)], dtype=np.uint8)

    out[mask_u8 > 127] = color
    return out


def apply_blur_patch(img_rgb: np.ndarray, mask_u8: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply heavy Gaussian or box blur inside the masked region."""
    k = rng.choice([15, 21, 31, 41, 51])
    if rng.random() < 0.7:
        blurred = cv2.GaussianBlur(img_rgb, (k, k), sigmaX=rng.uniform(6.0, 18.0))
    else:
        blurred = cv2.blur(img_rgb, (k, k))

    alpha = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (9, 9), 0)[..., None]
    out = blurred.astype(np.float32) * alpha + img_rgb.astype(np.float32) * (1.0 - alpha)
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_codec_and_sensor_degradation(
    img_rgb: np.ndarray,
    cfg: DegradationConfig,
    rng: random.Random,
) -> np.ndarray:
    """Simulate real-world compression, chroma subsampling, ringing, and sensor noise."""
    out = img_rgb.copy()
    h, w = out.shape[:2]

    # 1. YUV420 chroma subsampling (very common in anime MP4s & web video)
    if rng.random() < cfg.chroma_subsample_prob:
        ycrcb = cv2.cvtColor(out, cv2.COLOR_RGB2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        cr_small = cv2.resize(cr, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
        cb_small = cv2.resize(cb, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
        cr_up = cv2.resize(cr_small, (w, h), interpolation=cv2.INTER_LINEAR)
        cb_up = cv2.resize(cb_small, (w, h), interpolation=cv2.INTER_LINEAR)
        out = cv2.cvtColor(cv2.merge([y, cr_up, cb_up]), cv2.COLOR_YCrCb2RGB)

    # 2. Mild sharpening ringing halo (common in 2D anime encodes & re-scaled captures)
    if rng.random() < cfg.ringing_prob and cfg.domain in ("hybrid", "anime2d"):
        blurred = cv2.GaussianBlur(out, (5, 5), 1.0)
        amount = rng.uniform(0.3, 0.9)
        out = np.clip(out.astype(np.float32) * (1.0 + amount) - blurred.astype(np.float32) * amount, 0, 255).astype(np.uint8)

    # 3. Sensor / film grain noise (stronger for real photos, lighter for 2D animation)
    if rng.random() < cfg.noise_prob:
        max_sigma = 10.0 if cfg.domain == "anime2d" else 16.0
        sigma = rng.uniform(1.5, max_sigma)
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        if rng.random() < 0.5:
            # Color noise
            noise = np_rng.normal(0.0, sigma, size=out.shape).astype(np.float32)
        else:
            # Luminance/monochrome grain
            noise = np_rng.normal(0.0, sigma, size=(h, w, 1)).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # 4. JPEG compression (approximates both web images and DCT block artifacts in MP4/H.264)
    if rng.random() < cfg.jpeg_prob:
        quality = rng.randint(cfg.jpeg_quality_min, cfg.jpeg_quality_max)
        bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            out = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

    return out


def synthesize_occlusion_sample(
    clean_rgb: np.ndarray,
    cfg: DegradationConfig,
    rng: random.Random | None = None,
) -> SyntheticSample:
    """Create a paired (degraded, mask, clean) sample for segmenter & inpainter training."""
    rng = rng or random.Random()
    h, w = clean_rgb.shape[:2]

    # Normalize probabilities across occlusion categories.
    weights = [cfg.mosaic_prob, cfg.bar_prob, cfg.blur_patch_prob, cfg.clean_negative_prob]
    occ_type = rng.choices(["mosaic", "bar", "blur", "clean"], weights=weights, k=1)[0]

    if occ_type == "clean":
        mask = np.zeros((h, w), dtype=np.uint8)
        occluded = clean_rgb.copy()
    else:
        mask = _random_region_mask(h, w, rng)
        if occ_type == "mosaic":
            block = rng.randint(cfg.mosaic_min_block, cfg.mosaic_max_block)
            occluded = apply_mosaic(
                clean_rgb,
                mask,
                block_size=block,
                phase_x=rng.randint(0, block),
                phase_y=rng.randint(0, block),
            )
        elif occ_type == "bar":
            occluded = apply_solid_bar(clean_rgb, mask, cfg.white_bar_prob, rng)
        else:
            occluded = apply_blur_patch(clean_rgb, mask, rng)

    degraded = apply_codec_and_sensor_degradation(occluded, cfg, rng)
    return SyntheticSample(
        degraded_rgb=degraded,
        mask_u8=mask,
        clean_rgb=clean_rgb,
        occlusion_type=occ_type,
    )


def synthesize_sr_pair(
    clean_hr_rgb: np.ndarray,
    scale: int,
    cfg: DegradationConfig,
    rng: random.Random | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a Real-ESRGAN-style (LR, HR) pair suited for 2D animations & real photos."""
    rng = rng or random.Random()
    h, w = clean_hr_rgb.shape[:2]
    lr_h, lr_w = h // scale, w // scale

    # Ensure HR dimensions are exact multiples of scale.
    hr = clean_hr_rgb[: lr_h * scale, : lr_w * scale]
    work = hr.copy()

    # First-order blur
    if rng.random() < 0.7:
        k = rng.choice([3, 5, 7])
        sigma_x = rng.uniform(0.3, 1.8)
        sigma_y = rng.uniform(0.3, 1.8) if rng.random() < 0.5 else sigma_x
        work = cv2.GaussianBlur(work, (k, k), sigmaX=sigma_x, sigmaY=sigma_y)

    # Random intermediate resize (simulates double-scaled web/anime footage)
    if rng.random() < 0.5:
        mid_scale = rng.uniform(0.4, 1.1)
        mid_w = max(lr_w, int(w * mid_scale))
        mid_h = max(lr_h, int(h * mid_scale))
        interp = rng.choice([cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC])
        work = cv2.resize(work, (mid_w, mid_h), interpolation=interp)

    # Target downscale
    interp = rng.choice([cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC])
    lr = cv2.resize(work, (lr_w, lr_h), interpolation=interp)

    # Codec & noise degradation on LR frame
    lr = apply_codec_and_sensor_degradation(lr, cfg, rng)
    return lr, hr
