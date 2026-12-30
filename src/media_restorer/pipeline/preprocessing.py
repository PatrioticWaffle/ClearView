"""Pre-upscale cleanup: de-interlacing and edge-preserving JPEG/video de-artifacting."""

from __future__ import annotations

import cv2
import numpy as np

from media_restorer.config import PreprocessConfig


def deinterlace_frame(img_rgb: np.ndarray) -> np.ndarray:
    """Remove horizontal interlacing comb artifacts via edge-aware vertical field interpolation."""
    h, w = img_rgb.shape[:2]
    if h < 4:
        return img_rgb
    out = img_rgb.astype(np.float32)
    # Reconstruct odd scanlines by interpolating even neighbors, blended adaptively where comb diff is high.
    even_up = np.empty_like(out)
    even_up[0::2] = out[0::2]
    even_up[1:-1:2] = 0.5 * (out[0:-2:2] + out[2::2])
    if h % 2 == 0:
        even_up[-1] = out[-2]

    # Measure local vertical comb energy so static non-interlaced detail isn't needlessly softened.
    comb = np.abs(out[1::2] - even_up[1::2]).mean(axis=2, keepdims=True)
    alpha = np.clip((comb - 6.0) / 18.0, 0.0, 1.0)
    out[1::2] = even_up[1::2] * alpha + out[1::2] * (1.0 - alpha)
    return np.clip(out, 0, 255).astype(np.uint8)


def deartifact_frame(img_rgb: np.ndarray, strength: float) -> np.ndarray:
    """Strip heavy JPEG 8x8 blocks and H.264 macroblocking while preserving sharp edges/lineart.

    strength in [0.0, 1.0]:
      - 0.25-0.45: light cleanup for clean 2D animation/web video
      - 0.55-0.85: aggressive deblocking for heavily compressed footage
    """
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 1e-4:
        return img_rgb

    # Convert to YCrCb: aggressively smooth blocky chroma while edge-preserving luma.
    ycrcb = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb)
    y, cr, cb = cv2.split(ycrcb)

    # Edge-preserving bilateral filter on luminance (preserves 2D lineart & sharp edges).
    sigma_color = 12.0 + 38.0 * s
    sigma_space = 3.0 + 5.0 * s
    y_clean = cv2.bilateralFilter(y, d=5, sigmaColor=sigma_color, sigmaSpace=sigma_space)

    # Chroma subsampling/macroblock cleanup (chroma tolerates stronger smoothing).
    k_chroma = 5 if s < 0.6 else 7
    cr_clean = cv2.bilateralFilter(cr, d=k_chroma, sigmaColor=sigma_color * 1.4, sigmaSpace=sigma_space * 1.5)
    cb_clean = cv2.bilateralFilter(cb, d=k_chroma, sigmaColor=sigma_color * 1.4, sigmaSpace=sigma_space * 1.5)

    cleaned = cv2.cvtColor(cv2.merge([y_clean, cr_clean, cb_clean]), cv2.COLOR_YCrCb2RGB)

    # Blend according to strength so low settings remain subtle.
    blend = np.clip(0.35 + 0.65 * s, 0.0, 1.0)
    out = cleaned.astype(np.float32) * blend + img_rgb.astype(np.float32) * (1.0 - blend)
    return np.clip(out, 0, 255).astype(np.uint8)


def preprocess_frame(img_rgb: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """Run configured pre-upscale cleanup passes on an RGB24 frame."""
    out = img_rgb
    if cfg.deinterlace:
        out = deinterlace_frame(out)
    if cfg.deartifact_strength > 0.0:
        out = deartifact_frame(out, cfg.deartifact_strength)
    return out
