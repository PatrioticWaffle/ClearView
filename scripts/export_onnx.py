#!/usr/bin/env python3
"""Export ClearView PyTorch models (or Spandrel upscalers) to ONNX for the native C++ app."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from media_restorer.config import load_config
from media_restorer.models.inpainter import FFCInpainter
from media_restorer.models.segmenter import FrequencyAwareSegmenter
from media_restorer.models.upscaler import load_upscaler_model


class _SegmenterProbWrapper(nn.Module):
    """Wraps FrequencyAwareSegmenter to output probabilities in [0, 1] directly."""

    def __init__(self, seg: nn.Module) -> None:
        super().__init__()
        self.seg = seg

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.seg(rgb))


class _InpainterWrapper(nn.Module):
    def __init__(self, inp: FFCInpainter, preserve_mosaic_hint: bool) -> None:
        super().__init__()
        self.inp = inp
        self.preserve_mosaic_hint = preserve_mosaic_hint

    def forward(self, rgb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.inp(rgb, mask, preserve_mosaic_hint=self.preserve_mosaic_hint)


def _export(
    module: nn.Module,
    args: tuple[torch.Tensor, ...],
    out_path: Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]],
    opset: int = 17,
    fp16: bool = False,
) -> None:
    import importlib.util

    # Tracing FP16 on CPU fails for several PyTorch ops (e.g. bicubic/GroupNorm); trace on ROCm GPU when available.
    device = torch.device("cuda") if (fp16 and torch.cuda.is_available()) else torch.device("cpu")
    module = module.eval().to(device)
    args = tuple(a.to(device) for a in args)

    actual_fp16 = fp16
    if fp16:
        try:
            module = module.half()
            args = tuple(a.half() for a in args)
            with torch.inference_mode():
                module(*args)
        except (NotImplementedError, RuntimeError) as exc:
            print(f"[export_onnx] FP16 trace unsupported on {device} ({exc}); falling back to FP32.")
            module = module.float()
            args = tuple(a.float() for a in args)
            actual_fp16 = False

    out_path.parent.mkdir(parents=True, exist_ok=True)
    has_onnxscript = importlib.util.find_spec("onnxscript") is not None
    export_kwargs: dict = {
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
        "opset_version": opset,
        "do_constant_folding": True,
    }
    if not has_onnxscript:
        # Use legacy TorchScript exporter when onnxscript is not installed.
        export_kwargs["dynamo"] = False

    with torch.inference_mode():
        try:
            torch.onnx.export(module, args, str(out_path), **export_kwargs)
        except TypeError:
            # Older PyTorch versions do not accept the dynamo kwarg.
            export_kwargs.pop("dynamo", None)
            torch.onnx.export(module, args, str(out_path), **export_kwargs)
    print(f"Exported -> {out_path} ({'fp16' if actual_fp16 else 'fp32'}, opset={opset}, device={device.type})")


def main() -> None:
    p = argparse.ArgumentParser(description="Export ClearView models to ONNX for ClearView Native (C++).")
    p.add_argument("--model", choices=["segmenter", "inpainter", "upscaler", "all"], default="all")
    p.add_argument("--config", type=Path, default=Path("configs/ryzen_780m_laptop.yaml"))
    p.add_argument("--output-dir", type=Path, default=Path("onnx_models"))
    p.add_argument("--spandrel-weights", type=Path, default=None, help="Export a Spandrel upscaler (.pth/.safetensors)")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--fp16", action="store_true", help="Export FP16 weights for faster ROCm/MIGraphX inference")
    args = p.parse_args()

    cfg = load_config(args.config if args.config.exists() else None)
    if args.spandrel_weights:
        cfg.upscaler.spandrel_weights = str(args.spandrel_weights)

    if args.model in ("segmenter", "all"):
        seg = FrequencyAwareSegmenter(base_channels=cfg.segmenter.base_channels)
        if cfg.segmenter.weights:
            st = torch.load(cfg.segmenter.weights, map_location="cpu", weights_only=True)
            seg.load_state_dict(st["model"] if isinstance(st, dict) and "model" in st else st)
        dummy = torch.rand(1, 3, cfg.segmenter.input_size, cfg.segmenter.input_size)
        _export(
            _SegmenterProbWrapper(seg),
            (dummy,),
            args.output_dir / "segmenter.onnx",
            ["rgb"],
            ["mask_prob"],
            {"rgb": {2: "h", 3: "w"}, "mask_prob": {2: "h", 3: "w"}},
            opset=args.opset,
            fp16=args.fp16,
        )

    if args.model in ("inpainter", "all"):
        inp = FFCInpainter(
            base_channels=cfg.inpainter.base_channels,
            num_ffc_blocks=cfg.inpainter.num_ffc_blocks,
            onnx_safe=True,
        )
        if cfg.inpainter.weights:
            st = torch.load(cfg.inpainter.weights, map_location="cpu", weights_only=True)
            inp.load_state_dict(st["model"] if isinstance(st, dict) and "model" in st else st)
        sz = cfg.inpainter.roi_size
        dummy_rgb = torch.rand(1, 3, sz, sz)
        dummy_mask = torch.zeros(1, 1, sz, sz)
        _export(
            _InpainterWrapper(inp, cfg.inpainter.preserve_mosaic_hint),
            (dummy_rgb, dummy_mask),
            args.output_dir / "inpainter.onnx",
            ["rgb", "mask"],
            ["restored"],
            {"rgb": {2: "h", 3: "w"}, "mask": {2: "h", 3: "w"}, "restored": {2: "h", 3: "w"}},
            opset=args.opset,
            fp16=args.fp16,
        )

    if args.model in ("upscaler", "all"):
        up, scale = load_upscaler_model(
            scale=cfg.upscaler.scale,
            num_channels=cfg.upscaler.num_channels,
            num_blocks=cfg.upscaler.num_blocks,
            weights=cfg.upscaler.weights,
            spandrel_weights=cfg.upscaler.spandrel_weights,
            device="cpu",
        )
        dummy = torch.rand(1, 3, 128, 128)
        _export(
            up,
            (dummy,),
            args.output_dir / f"upscaler_{scale}x.onnx",
            ["lr"],
            ["sr"],
            {"lr": {2: "h", 3: "w"}, "sr": {2: "h_out", 3: "w_out"}},
            opset=args.opset,
            fp16=args.fp16,
        )


if __name__ == "__main__":
    main()
