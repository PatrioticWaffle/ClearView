"""Offline generative restoration stages: SDXL-Inpaint, ProPainter, ControlNet Tile, and Face/YOLO Detailer.

All diffusion pipelines explicitly disable safety checkers and honor runtime.offline_only
for 100% local execution, with VAE tiling/slicing and CPU offloading for 16 GB ROCm VRAM.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from media_restorer.config import (
    FaceDetailerConfig,
    GenerativeRefineConfig,
    InpainterConfig,
    RuntimeConfig,
)
from media_restorer.utils.device import clear_vram
from media_restorer.utils.image_ops import (
    ROIBox,
    extract_roi_components,
    feather_composite_roi,
    run_tiled_rgb,
)


def _strip_safety_checker(pipe) -> None:
    """Ensure local offline pipelines run without external/safety checker filters."""
    if hasattr(pipe, "safety_checker"):
        pipe.safety_checker = None
    if hasattr(pipe, "feature_extractor"):
        pipe.feature_extractor = None
    if hasattr(pipe, "requires_safety_checker"):
        pipe.requires_safety_checker = False


def _enable_vram_savers(pipe, device: torch.device, offload: bool) -> None:
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    if hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()
    if device.type == "cuda":
        if offload and hasattr(pipe, "enable_model_cpu_offload"):
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(device)
    else:
        pipe.to("cpu")


class SDXLInpaintStage:
    """ROI-cropped local SDXL / SD Inpainting stage for erasing watermarks, objects, or bars."""

    def __init__(
        self,
        cfg: InpainterConfig,
        runtime: RuntimeConfig,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.cfg = cfg
        self.runtime = runtime
        self.device = device
        self.dtype = dtype
        self.pipe = None

    def __enter__(self) -> "SDXLInpaintStage":
        if not self.cfg.enabled or not self.cfg.sdxl_model_path:
            return self
        try:
            from diffusers import AutoPipelineForInpainting  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "diffusers is required for SDXL-Inpaint. Install with: pip install -e '.[diffusion]'"
            ) from exc

        load_kwargs = {
            "torch_dtype": self.dtype,
            "local_files_only": self.runtime.offline_only,
            "safety_checker": None,
            "requires_safety_checker": False,
        }
        try:
            self.pipe = AutoPipelineForInpainting.from_pretrained(self.cfg.sdxl_model_path, **load_kwargs)
        except TypeError:
            # SDXL pipelines do not accept safety_checker kwarg in __init__
            load_kwargs.pop("safety_checker", None)
            load_kwargs.pop("requires_safety_checker", None)
            self.pipe = AutoPipelineForInpainting.from_pretrained(self.cfg.sdxl_model_path, **load_kwargs)

        _strip_safety_checker(self.pipe)
        _enable_vram_savers(self.pipe, self.device, self.runtime.offload_between_stages)
        return self

    def __exit__(self, *args) -> None:
        self.pipe = None
        clear_vram()

    def inpaint_frame(self, frame_rgb: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
        if self.pipe is None or not mask_u8.any():
            return frame_rgb

        # SDXL prefers 1024px or 768px ROI crops; snap to multiple of 8.
        roi_sz = max(512, (self.cfg.roi_size // 8) * 8)
        rois = extract_roi_components(frame_rgb, mask_u8, pad=self.cfg.roi_pad, roi_size=roi_sz)
        result = frame_rgb.copy()
        gen = torch.Generator(device="cpu").manual_seed(self.runtime.seed)

        for crop_img, crop_mask, box in rois:
            pil_img = Image.fromarray(crop_img)
            pil_mask = Image.fromarray(crop_mask)
            out_pil = self.pipe(
                prompt=self.cfg.prompt,
                negative_prompt=self.cfg.negative_prompt,
                image=pil_img,
                mask_image=pil_mask,
                num_inference_steps=self.cfg.steps,
                guidance_scale=self.cfg.guidance_scale,
                strength=0.95,
                generator=gen,
            ).images[0]
            restored_crop = np.array(out_pil.convert("RGB"), dtype=np.uint8)
            result = feather_composite_roi(result, restored_crop, mask_u8, box, feather_px=self.cfg.feather_px)
        return result


class ProPainterVideoAdapter:
    """Adapter for running a local ProPainter checkout on a video scene chunk (frames + masks)."""

    def __init__(self, cfg: InpainterConfig) -> None:
        self.cfg = cfg

    def is_available(self) -> bool:
        if not self.cfg.propainter_root:
            return False
        script = Path(self.cfg.propainter_root) / "inference_propainter.py"
        return script.is_file()

    def inpaint_scene(self, frames_rgb: list[np.ndarray], masks_u8: list[np.ndarray]) -> list[np.ndarray] | None:
        """Run local ProPainter on a sequence of frames + masks, returning restored RGB frames."""
        if not self.is_available() or not any(m.any() for m in masks_u8):
            return None

        root = Path(self.cfg.propainter_root or "")
        script = root / "inference_propainter.py"

        with tempfile.TemporaryDirectory(prefix="clearview_propainter_") as tmp:
            tmp_path = Path(tmp)
            img_dir = tmp_path / "frames"
            msk_dir = tmp_path / "masks"
            out_dir = tmp_path / "out"
            img_dir.mkdir()
            msk_dir.mkdir()

            for i, (f, m) in enumerate(zip(frames_rgb, masks_u8)):
                cv2.imwrite(str(img_dir / f"{i:05d}.png"), cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(msk_dir / f"{i:05d}.png"), m)

            cmd = [
                sys.executable,
                str(script),
                "--video",
                str(img_dir),
                "--mask",
                str(msk_dir),
                "--output",
                str(out_dir),
                "--save_frames",
                "--fp16",
            ]
            proc = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True)
            if proc.returncode != 0:
                print(f"[ProPainter] Failed (falling back to FFCInpainter): {proc.stderr[-300:]}")
                return None

            # Locate saved restored PNGs under out_dir/**/frames/*.png
            candidates = sorted(out_dir.rglob("*.png"))
            frame_pngs = [p for p in candidates if "mask" not in p.name.lower()]
            if len(frame_pngs) < len(frames_rgb):
                return None

            restored: list[np.ndarray] = []
            for p, orig in zip(frame_pngs[: len(frames_rgb)], frames_rgb):
                bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if bgr is None:
                    return None
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if rgb.shape[:2] != orig.shape[:2]:
                    rgb = cv2.resize(rgb, (orig.shape[1], orig.shape[0]), interpolation=cv2.INTER_CUBIC)
                restored.append(rgb)
            return restored


class ControlNetTileStage:
    """Detail Hallucination / Creativity pass using Tiled ControlNet Img2Img.

    creativity (denoise strength):
      - 0.10-0.20: strict pixel fidelity with crisp micro-detail sharpening
      - 0.40-0.60: generative synthesis of fine textures on blurry sources
    """

    def __init__(
        self,
        cfg: GenerativeRefineConfig,
        runtime: RuntimeConfig,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.cfg = cfg
        self.runtime = runtime
        self.device = device
        self.dtype = dtype
        self.pipe = None

    def __enter__(self) -> "ControlNetTileStage":
        if (
            not self.cfg.enabled
            or self.cfg.creativity <= 0.01
            or not self.cfg.base_model_path
            or not self.cfg.controlnet_tile_path
        ):
            return self

        try:
            from diffusers import (  # type: ignore
                ControlNetModel,
                StableDiffusionControlNetImg2ImgPipeline,
                StableDiffusionXLControlNetImg2ImgPipeline,
            )
        except ImportError as exc:
            raise ImportError(
                "diffusers is required for ControlNet Tile refinement. Install with: pip install -e '.[diffusion]'"
            ) from exc

        controlnet = ControlNetModel.from_pretrained(
            self.cfg.controlnet_tile_path,
            torch_dtype=self.dtype,
            local_files_only=self.runtime.offline_only,
        )

        # Auto-detect SDXL vs SD1.5 from model_index.json when available.
        is_xl = False
        idx_file = Path(self.cfg.base_model_path) / "model_index.json"
        if idx_file.is_file() and "XL" in idx_file.read_text(encoding="utf-8", errors="ignore"):
            is_xl = True

        pipe_cls = StableDiffusionXLControlNetImg2ImgPipeline if is_xl else StableDiffusionControlNetImg2ImgPipeline
        kwargs = {
            "controlnet": controlnet,
            "torch_dtype": self.dtype,
            "local_files_only": self.runtime.offline_only,
        }
        if not is_xl:
            kwargs["safety_checker"] = None
            kwargs["requires_safety_checker"] = False

        self.pipe = pipe_cls.from_pretrained(self.cfg.base_model_path, **kwargs)
        _strip_safety_checker(self.pipe)
        _enable_vram_savers(self.pipe, self.device, self.runtime.offload_between_stages)
        return self

    def __exit__(self, *args) -> None:
        self.pipe = None
        clear_vram()

    def refine_frame(self, upscaled_rgb: np.ndarray) -> np.ndarray:
        if self.pipe is None:
            return upscaled_rgb

        strength = float(np.clip(self.cfg.creativity, 0.05, 0.85))
        gen = torch.Generator(device="cpu").manual_seed(self.runtime.seed)

        def _refine_tile(tile_rgb: np.ndarray) -> np.ndarray:
            th, tw = tile_rgb.shape[:2]
            # Snap dimensions to multiple of 8 for VAE compatibility.
            nw = max(64, ((tw + 7) // 8) * 8)
            nh = max(64, ((th + 7) // 8) * 8)
            work = cv2.resize(tile_rgb, (nw, nh), interpolation=cv2.INTER_CUBIC) if (nw != tw or nh != th) else tile_rgb
            pil_tile = Image.fromarray(work)
            out_pil = self.pipe(
                prompt=self.cfg.prompt,
                negative_prompt=self.cfg.negative_prompt,
                image=pil_tile,
                control_image=pil_tile,
                strength=strength,
                num_inference_steps=max(4, self.cfg.steps),
                guidance_scale=self.cfg.guidance_scale,
                controlnet_conditioning_scale=self.cfg.controlnet_scale,
                generator=gen,
            ).images[0]
            out_np = np.array(out_pil.convert("RGB"), dtype=np.uint8)
            if out_np.shape[:2] != (th, tw):
                out_np = cv2.resize(out_np, (tw, th), interpolation=cv2.INTER_AREA)
            return out_np

        return run_tiled_rgb(
            upscaled_rgb,
            fn=_refine_tile,
            scale=1,
            tile_size=self.cfg.tile_size,
            overlap=self.cfg.tile_overlap,
        )


class FaceDetailerStage:
    """Dedicated face & anatomy restoration via CodeFormer, GFPGAN, and/or YOLO ADetailer crops."""

    def __init__(self, cfg: FaceDetailerConfig, device: torch.device) -> None:
        self.cfg = cfg
        self.device = device
        self._gfpgan = None
        self._yolo = None

    def __enter__(self) -> "FaceDetailerStage":
        if not self.cfg.enabled:
            return self

        # 1. Optional GFPGAN / CodeFormer restorer
        if self.cfg.gfpgan_weights and self.cfg.backend in ("auto", "gfpgan"):
            try:
                from gfpgan import GFPGANer  # type: ignore

                self._gfpgan = GFPGANer(
                    model_path=self.cfg.gfpgan_weights,
                    upscale=1,
                    arch="clean",
                    channel_multiplier=2,
                    bg_upsampler=None,
                    device=self.device,
                )
            except Exception as exc:
                print(f"[FaceDetailer] GFPGAN unavailable: {exc}")

        # 2. Optional YOLO face/hand detector (ADetailer-style ROI re-rendering)
        if self.cfg.yolo_weights:
            try:
                from ultralytics import YOLO  # type: ignore

                self._yolo = YOLO(self.cfg.yolo_weights)
            except Exception as exc:
                print(f"[FaceDetailer] YOLO detector unavailable: {exc}")

        return self

    def __exit__(self, *args) -> None:
        self._gfpgan = None
        self._yolo = None
        clear_vram()

    def restore_frame(
        self,
        frame_rgb: np.ndarray,
        refine_fn=None,
    ) -> np.ndarray:
        """Restore detected faces/hands and blend according to cfg.fidelity_weight."""
        if not self.cfg.enabled:
            return frame_rgb

        out = frame_rgb.copy()
        w_fid = float(np.clip(self.cfg.fidelity_weight, 0.0, 1.0))

        # Pass A: GFPGAN dedicated face enhancer (blended with fidelity_weight)
        if self._gfpgan is not None:
            bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
            _, _, restored_bgr = self._gfpgan.enhance(
                bgr,
                has_aligned=False,
                only_center_face=False,
                paste_back=True,
                weight=1.0 - w_fid,
            )
            if restored_bgr is not None:
                out = cv2.cvtColor(restored_bgr, cv2.COLOR_BGR2RGB)

        # Pass B: YOLO ADetailer-style region detection (faces, hands, eyes) -> crop -> refine -> feather blend
        if self._yolo is not None:
            h, w = out.shape[:2]
            preds = self._yolo.predict(out, conf=self.cfg.yolo_conf, verbose=False)
            for res in preds:
                if res.boxes is None:
                    continue
                for xyxy in res.boxes.xyxy.cpu().numpy():
                    x1, y1, x2, y2 = [int(v) for v in xyxy]
                    pad = self.cfg.crop_pad
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    side = max(x2 - x1, y2 - y1) + 2 * pad
                    bx1 = max(0, cx - side // 2)
                    by1 = max(0, cy - side // 2)
                    bx2 = min(w, bx1 + side)
                    by2 = min(h, by1 + side)
                    bx1 = max(0, bx2 - side)
                    by1 = max(0, by2 - side)
                    box = ROIBox(bx1, by1, bx2, by2)
                    if box.width < 16 or box.height < 16:
                        continue

                    crop = cv2.resize(out[by1:by2, bx1:bx2], (self.cfg.crop_size, self.cfg.crop_size), interpolation=cv2.INTER_CUBIC)
                    if refine_fn is not None:
                        refined = refine_fn(crop)
                    else:
                        # Lightweight local unsharp detail restoration fallback if no generative refiner attached
                        blur = cv2.GaussianBlur(crop, (5, 5), 1.0)
                        refined = np.clip(crop.astype(np.float32) * 1.35 - blur.astype(np.float32) * 0.35, 0, 255).astype(np.uint8)

                    # Blend refined crop with original using fidelity_weight
                    blended_crop = np.clip(
                        refined.astype(np.float32) * (1.0 - w_fid * 0.5) + crop.astype(np.float32) * (w_fid * 0.5),
                        0,
                        255,
                    ).astype(np.uint8)
                    full_mask = np.zeros((h, w), dtype=np.uint8)
                    cv2.ellipse(
                        full_mask,
                        ((bx1 + bx2) // 2, (by1 + by2) // 2),
                        (max(1, box.width // 2 - 4), max(1, box.height // 2 - 4)),
                        0,
                        0,
                        360,
                        255,
                        -1,
                    )
                    out = feather_composite_roi(out, blended_crop, full_mask, box, feather_px=21)

        return out
