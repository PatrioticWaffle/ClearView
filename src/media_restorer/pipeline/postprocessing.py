"""Post-upscale color matching (Wavelet & Reinhard) and organic film-grain synthesis."""

from __future__ import annotations

import cv2
import numpy as np

from media_restorer.config import PostprocessConfig


def wavelet_color_fix(target_rgb: np.ndarray, source_rgb: np.ndarray, levels: int = 5) -> np.ndarray:
    """Preserve high-frequency details from target_rgb while locking low-frequency color to source_rgb.

    Prevents diffusion / ControlNet Tile passes from drifting hues or skin tones.
    """
    h, w = target_rgb.shape[:2]
    src = cv2.resize(source_rgb, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    tgt = target_rgb.astype(np.float32)

    def _low_freq(img: np.ndarray) -> np.ndarray:
        cur = img
        for i in range(levels):
            r = 2 ** i
            k = r * 2 + 1
            cur = cv2.GaussianBlur(cur, (k, k), sigmaX=float(r))
        return cur

    tgt_low = _low_freq(tgt)
    src_low = _low_freq(src)
    tgt_high = tgt - tgt_low
    return np.clip(tgt_high + src_low, 0.0, 255.0).astype(np.uint8)


def reinhard_color_transfer(target_rgb: np.ndarray, source_rgb: np.ndarray) -> np.ndarray:
    """Match Lab color mean and standard deviation of target_rgb to source_rgb."""
    h, w = target_rgb.shape[:2]
    src = cv2.resize(source_rgb, (w, h), interpolation=cv2.INTER_AREA)

    tgt_lab = cv2.cvtColor(target_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    src_lab = cv2.cvtColor(src, cv2.COLOR_RGB2LAB).astype(np.float32)

    for c in range(3):
        t_mean, t_std = tgt_lab[..., c].mean(), max(float(tgt_lab[..., c].std()), 1e-4)
        s_mean, s_std = src_lab[..., c].mean(), max(float(src_lab[..., c].std()), 1e-4)
        tgt_lab[..., c] = (tgt_lab[..., c] - t_mean) * (s_std / t_std) + s_mean

    tgt_lab = np.clip(tgt_lab, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(tgt_lab, cv2.COLOR_LAB2RGB)


def apply_film_grain(
    img_rgb: np.ndarray,
    strength: float,
    grain_size: float = 1.0,
    seed: int | None = None,
) -> np.ndarray:
    """Overlay luma-weighted organic film grain to hide overly smooth 'plastic' AI surfaces."""
    s = float(np.clip(strength, 0.0, 0.5))
    if s <= 1e-4:
        return img_rgb

    h, w = img_rgb.shape[:2]
    rng = np.random.default_rng(seed)

    gs = max(1.0, float(grain_size))
    gh, gw = max(1, int(round(h / gs))), max(1, int(round(w / gs)))
    # Mostly monochrome photographic grain + subtle chroma speckle.
    luma_noise = rng.normal(0.0, 1.0, size=(gh, gw, 1)).astype(np.float32)
    chroma_noise = rng.normal(0.0, 0.25, size=(gh, gw, 3)).astype(np.float32)
    noise = luma_noise + chroma_noise
    if gh != h or gw != w:
        noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_LINEAR)

    # Photographic grain peaks in midtones and tapers off in deep shadows & blown highlights.
    f = img_rgb.astype(np.float32) / 255.0
    luma = 0.299 * f[..., 0:1] + 0.587 * f[..., 1:2] + 0.114 * f[..., 2:3]
    midtone_weight = 4.0 * luma * (1.0 - luma)
    midtone_weight = 0.35 + 0.65 * midtone_weight

    out = f + noise * s * midtone_weight
    return np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)


def postprocess_frame(
    restored_rgb: np.ndarray,
    original_rgb: np.ndarray,
    cfg: PostprocessConfig,
    frame_seed: int | None = None,
) -> np.ndarray:
    """Apply configured color matching and optional organic film grain."""
    out = restored_rgb
    mode = (cfg.color_fix or "none").lower()
    if mode == "wavelet":
        out = wavelet_color_fix(out, original_rgb)
    elif mode == "reinhard":
        out = reinhard_color_transfer(out, original_rgb)

    if cfg.grain_strength > 0.0:
        out = apply_film_grain(out, cfg.grain_strength, cfg.grain_size, seed=frame_seed)
    return out
