"""Context-managed inference stages with explicit ROCm VRAM loading and offloading."""

from __future__ import annotations

import cv2
import numpy as np
import torch

from media_restorer.config import InpainterConfig, SegmenterConfig, UpscalerConfig
from media_restorer.models.inpainter import FFCInpainter
from media_restorer.models.lama import LAMA_SIZE_MULTIPLE, load_lama
from media_restorer.models.segmenter import FrequencyAwareSegmenter
from media_restorer.models.upscaler import load_upscaler_model
from media_restorer.models.yolo_detector import YoloSegDetector
from media_restorer.utils.device import autocast_context, clear_vram
from media_restorer.utils.image_ops import (
    compute_tile_coords,
    extract_roi_components,
    feather_composite_roi,
    make_tile_weight,
    postprocess_mask,
)


def _rgb_to_tensor(img_rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(img_rgb)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    return t.to(device, non_blocking=True)


def _tensor_to_rgb(t: torch.Tensor) -> np.ndarray:
    arr = t.squeeze(0).detach().float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
    return (arr * 255.0 + 0.5).astype(np.uint8)


class SegmenterStage:
    """Stage 1: Detects occlusion/mosaic/bar masks and releases VRAM on exit."""

    def __init__(self, cfg: SegmenterConfig, device: torch.device, dtype: torch.dtype) -> None:
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.model: FrequencyAwareSegmenter | None = None
        self.detector: YoloSegDetector | None = None

    def load(self) -> "SegmenterStage":
        if not self.cfg.enabled:
            return self
        if self.cfg.backend != "clearview":
            self.detector = YoloSegDetector(
                self.cfg.backend,
                onnx_path=self.cfg.detector_onnx,
                conf=self.cfg.detector_conf,
                use_gpu=self.device.type == "cuda",
            )
            return self
        model = FrequencyAwareSegmenter(base_channels=self.cfg.base_channels)
        if self.cfg.weights:
            state = torch.load(self.cfg.weights, map_location="cpu", weights_only=True)
            model.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state)
        self.model = model.to(self.device).eval()
        return self

    def unload(self) -> None:
        self.model = None
        self.detector = None
        clear_vram()

    def __enter__(self) -> "SegmenterStage":
        return self.load()

    def __exit__(self, *args) -> None:
        self.unload()

    def predict_mask(self, frame_rgb: np.ndarray) -> np.ndarray:
        """Return uint8 binary mask {0, 255} matching frame_rgb HxW."""
        h, w = frame_rgb.shape[:2]
        if self.cfg.enabled and self.detector is not None:
            probs, _ = self.detector.detect(frame_rgb)
            return postprocess_mask(
                probs, threshold=0.5, dilate_px=self.cfg.dilate_px, min_area_px=self.cfg.min_area_px
            )
        if not self.cfg.enabled or self.model is None:
            return np.zeros((h, w), dtype=np.uint8)

        # Resize longest edge to input_size (multiple of 16) for fast detection.
        scale = self.cfg.input_size / max(h, w)
        if scale < 1.0:
            nh = max(16, (int(h * scale) // 16) * 16)
            nw = max(16, (int(w * scale) // 16) * 16)
            resized = cv2.resize(frame_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        else:
            nh = max(16, (h // 16) * 16)
            nw = max(16, (w // 16) * 16)
            resized = cv2.resize(frame_rgb, (nw, nh), interpolation=cv2.INTER_AREA) if (nh != h or nw != w) else frame_rgb

        inp = _rgb_to_tensor(resized, self.device)
        with torch.inference_mode(), autocast_context(self.device, self.dtype):
            logits = self.model(inp)
            probs = torch.sigmoid(logits).squeeze(0).squeeze(0).float().cpu().numpy()

        if probs.shape != (h, w):
            probs = cv2.resize(probs, (w, h), interpolation=cv2.INTER_LINEAR)

        return postprocess_mask(
            probs,
            threshold=self.cfg.threshold,
            dilate_px=self.cfg.dilate_px,
            min_area_px=self.cfg.min_area_px,
        )


class InpainterStage:
    """Stage 2: ROI-cropped inpainting (custom FFC-UNet or pretrained big-LaMa) with feathered compositing."""

    def __init__(self, cfg: InpainterConfig, device: torch.device, dtype: torch.dtype) -> None:
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.model: torch.nn.Module | None = None
        self.is_lama = cfg.backend == "lama"

    def load(self) -> "InpainterStage":
        if not self.cfg.enabled:
            return self
        if self.is_lama:
            if not self.cfg.lama_weights:
                raise ValueError(
                    "inpainter.backend is 'lama' but inpainter.lama_weights is not set "
                    "(download it with: python scripts/download_models.py --only big-lama)"
                )
            self.model = load_lama(self.cfg.lama_weights, self.device)
            return self
        model = FFCInpainter(
            base_channels=self.cfg.base_channels,
            num_ffc_blocks=self.cfg.num_ffc_blocks,
            onnx_safe=self.cfg.onnx_safe,
        )
        if self.cfg.weights:
            state = torch.load(self.cfg.weights, map_location="cpu", weights_only=True)
            model.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state)
        self.model = model.to(self.device).eval()
        return self

    def unload(self) -> None:
        self.model = None
        clear_vram()

    def __enter__(self) -> "InpainterStage":
        return self.load()

    def __exit__(self, *args) -> None:
        self.unload()

    def inpaint_frame(self, frame_rgb: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
        """Restore masked regions via padded ROI crops and feather-blend back into frame_rgb."""
        if not self.cfg.enabled or self.model is None or not mask_u8.any():
            return frame_rgb

        roi_size = self.cfg.roi_size
        if self.is_lama:  # LaMa needs H and W divisible by 8
            roi_size = -(-roi_size // LAMA_SIZE_MULTIPLE) * LAMA_SIZE_MULTIPLE
        rois = extract_roi_components(
            frame_rgb,
            mask_u8,
            pad=self.cfg.roi_pad,
            roi_size=roi_size,
        )
        result = frame_rgb.copy()
        for crop_img, crop_mask, box in rois:
            img_t = _rgb_to_tensor(crop_img, self.device)
            mask_t = (
                torch.from_numpy(crop_mask).unsqueeze(0).unsqueeze(0).float().to(self.device, non_blocking=True) / 255.0
            )
            if self.is_lama:
                # Resizing the crop smears hole/mosaic colors a pixel or two past the mask edge, and LaMa
                # fills from the boundary it sees, so a dark or blocky ring would bleed into the fill.
                # Grow LaMa's mask over that ring; compositing below still uses the original mask.
                lama_mask = cv2.dilate((crop_mask > 127).astype(np.uint8), np.ones((5, 5), np.uint8))
                lama_mask_t = torch.from_numpy(lama_mask).unsqueeze(0).unsqueeze(0).float().to(self.device)
                # LaMa uses torch.fft, which on GPU only supports power-of-two sizes in half precision; use float32.
                with torch.inference_mode():
                    out_t = self.model(img_t, lama_mask_t)
            else:
                with torch.inference_mode(), autocast_context(self.device, self.dtype):
                    out_t = self.model(
                        img_t,
                        mask_t,
                        preserve_mosaic_hint=self.cfg.preserve_mosaic_hint,
                    )
            restored_crop = _tensor_to_rgb(out_t)
            result = feather_composite_roi(
                result,
                restored_crop,
                mask_u8,
                box,
                feather_px=self.cfg.feather_px,
            )
        return result


class UpscalerStage:
    """Stage 3: Tiled super-resolution (custom CompactSPANUpscaler or Spandrel checkpoint)."""

    def __init__(self, cfg: UpscalerConfig, device: torch.device, dtype: torch.dtype) -> None:
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.model: torch.nn.Module | None = None
        self.scale: int = cfg.scale

    def load(self) -> "UpscalerStage":
        if not self.cfg.enabled:
            self.scale = 1
            return self
        self.model, self.scale = load_upscaler_model(
            scale=self.cfg.scale,
            num_channels=self.cfg.num_channels,
            num_blocks=self.cfg.num_blocks,
            weights=self.cfg.weights,
            spandrel_weights=self.cfg.spandrel_weights,
            device=self.device,
        )
        if self.device.type == "cpu":
            # oneDNN's convolutions are faster on channels-last weights: Real-ESRGAN anime 6B ran 15-30%
            # faster on a 4-core CPU. GPUs are left alone (MIOpen's NHWC support varies by version).
            self.model = self.model.to(memory_format=torch.channels_last)
        return self

    def unload(self) -> None:
        self.model = None
        clear_vram()

    def __enter__(self) -> "UpscalerStage":
        return self.load()

    def __exit__(self, *args) -> None:
        self.unload()

    def upscale_frame(self, frame_rgb: np.ndarray) -> np.ndarray:
        if not self.cfg.enabled or self.model is None:
            return frame_rgb

        # Tiles are cut, upscaled and blended on the model's device, and only the finished 8-bit frame
        # comes back. Copying every float32 tile to the CPU and blending 4K frames in NumPy used to cost
        # about as much as the model itself.
        s = self.scale
        overlap = self.cfg.tile_overlap
        h, w = frame_rgb.shape[:2]
        with torch.inference_mode():
            src = torch.from_numpy(np.ascontiguousarray(frame_rgb)).to(self.device, non_blocking=True)
            src = src.permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
            acc = torch.zeros((1, 3, h * s, w * s), dtype=torch.float32, device=self.device)
            w_acc = torch.zeros((1, 1, h * s, w * s), dtype=torch.float32, device=self.device)
            weights: dict[tuple[int, int], torch.Tensor] = {}

            for y1, y2 in compute_tile_coords(h, self.cfg.tile_size, overlap):
                for x1, x2 in compute_tile_coords(w, self.cfg.tile_size, overlap):
                    with autocast_context(self.device, self.dtype):
                        out = self.model(src[:, :, y1:y2, x1:x2])
                    out = out.float().clamp_(0.0, 1.0)
                    th, tw = out.shape[-2:]
                    weight = weights.get((th, tw))
                    if weight is None:
                        weight = torch.from_numpy(make_tile_weight(th, tw, overlap * s)).to(self.device)
                        weight = weights[(th, tw)] = weight[None, None]
                    acc[:, :, y1 * s:y2 * s, x1 * s:x2 * s] += out * weight
                    w_acc[:, :, y1 * s:y2 * s, x1 * s:x2 * s] += weight

            img = acc.div_(w_acc.clamp_min_(1e-6)).mul_(255.0).add_(0.5).clamp_(0.0, 255.0)
            return img.to(torch.uint8).squeeze(0).permute(1, 2, 0).cpu().numpy()
