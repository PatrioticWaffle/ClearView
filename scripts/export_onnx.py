#!/usr/bin/env python3
"""Export ClearView PyTorch models (or Spandrel upscalers) to single-file dynamic ONNX for ClearView Native."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from media_restorer.config import default_config_path, load_config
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
    weight_note: str = "",
) -> None:
    # Trace FP16 on CUDA/ROCm GPU when available; fall back cleanly to FP32 on CPU if any op lacks Half support.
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
    # Remove any stale split external data file from previous Dynamo exports.
    stale_data = Path(str(out_path) + ".data")
    if stale_data.exists():
        stale_data.unlink()

    # Force legacy TorchScript ONNX exporter (`dynamo=False`) so `dynamic_axes` produces genuine
    # dynamic (H, W) shapes in a self-contained single `.onnx` file compatible with TensorRT/CUDA/ROCm/CPU.
    export_kwargs: dict = {
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
        "opset_version": opset,
        "do_constant_folding": True,
        "dynamo": False,
    }

    with torch.inference_mode():
        try:
            torch.onnx.export(module, args, str(out_path), **export_kwargs)
        except TypeError:
            # Older PyTorch versions (<2.5) do not accept the `dynamo` kwarg.
            export_kwargs.pop("dynamo", None)
            torch.onnx.export(module, args, str(out_path), **export_kwargs)

    # Inline external data if onnx chose to spill large weights (>2GB check or custom exporter behavior).
    if stale_data.exists():
        try:
            import onnx  # type: ignore

            model_proto = onnx.load(str(out_path), load_external_data=True)
            onnx.save_model(model_proto, str(out_path), save_as_external_data=False)
            stale_data.unlink(missing_ok=True)
        except Exception:
            pass

    note_suffix = f" [{weight_note}]" if weight_note else ""
    print(f"Exported -> {out_path} ({'fp16' if actual_fp16 else 'fp32'}, opset={opset}, device={device.type}){note_suffix}")


def main() -> None:
    p = argparse.ArgumentParser(description="Export ClearView models to ONNX for ClearView Native (C++).")
    p.add_argument("--model", choices=["segmenter", "inpainter", "upscaler", "all"], default="all")
    p.add_argument("--config", type=Path, default=default_config_path("configs/ryzen_780m_laptop.yaml"))
    p.add_argument("--output-dir", type=Path, default=Path("onnx_models"))
    p.add_argument("--spandrel-weights", type=Path, default=None, help="Export a Spandrel upscaler (.pth/.safetensors)")
    p.add_argument(
        "--upscaler-name",
        default=None,
        help="Output filename for the upscaler (default: upscaler_<scale>x.onnx, which ClearView Native loads)",
    )
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--fp16", action="store_true", help="Export FP16 weights for faster GPU TensorCore/ROCm inference")
    args = p.parse_args()

    cfg = load_config(args.config if args.config.exists() else None)
    if args.spandrel_weights:
        cfg.upscaler.spandrel_weights = str(args.spandrel_weights)

    if args.model in ("segmenter", "all"):
        seg = FrequencyAwareSegmenter(base_channels=cfg.segmenter.base_channels)
        if cfg.segmenter.weights:
            st = torch.load(cfg.segmenter.weights, map_location="cpu", weights_only=True)
            seg.load_state_dict(st["model"] if isinstance(st, dict) and "model" in st else st)
            note = f"trained: {cfg.segmenter.weights}"
        else:
            note = "untrained baseline (empty-mask prior; use Brush Mask or train_segmenter)"
        dummy = torch.rand(1, 3, 256, 256)
        _export(
            _SegmenterProbWrapper(seg),
            (dummy,),
            args.output_dir / "segmenter.onnx",
            ["rgb"],
            ["mask_prob"],
            {"rgb": {2: "h", 3: "w"}, "mask_prob": {2: "h", 3: "w"}},
            opset=args.opset,
            fp16=args.fp16,
            weight_note=note,
        )

    if args.model in ("inpainter", "all") and cfg.inpainter.backend == "lama" and cfg.inpainter.lama_weights:
        from media_restorer.models.lama import export_lama_onnx

        out_path = args.output_dir / "inpainter.onnx"
        Path(str(out_path) + ".data").unlink(missing_ok=True)
        if args.fp16:
            print("[export_onnx] LaMa is exported in fp32 (its FFT layers don't support fp16 at these sizes).")
        export_lama_onnx(cfg.inpainter.lama_weights, out_path)
        print(f"Exported -> {out_path} (fp32, opset=18, LaMa: {cfg.inpainter.lama_weights})")
    elif args.model in ("inpainter", "all"):
        inp = FFCInpainter(
            base_channels=cfg.inpainter.base_channels,
            num_ffc_blocks=cfg.inpainter.num_ffc_blocks,
            onnx_safe=True,
        )
        if cfg.inpainter.weights:
            st = torch.load(cfg.inpainter.weights, map_location="cpu", weights_only=True)
            inp.load_state_dict(st["model"] if isinstance(st, dict) and "model" in st else st)
            note = f"trained: {cfg.inpainter.weights}"
        else:
            note = "untrained baseline (smooth depixelation hint; train_inpainter for generative detail)"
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
            weight_note=note,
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
        if cfg.upscaler.spandrel_weights:
            note = f"spandrel: {cfg.upscaler.spandrel_weights}"
        elif cfg.upscaler.weights:
            note = f"trained: {cfg.upscaler.weights}"
        else:
            note = "untrained baseline (clean bicubic 4x; pass --spandrel-weights for Real-ESRGAN/SPAN)"
        dummy = torch.rand(1, 3, 128, 128)
        _export(
            up,
            (dummy,),
            args.output_dir / (args.upscaler_name or f"upscaler_{scale}x.onnx"),
            ["lr"],
            ["sr"],
            {"lr": {2: "h", 3: "w"}, "sr": {2: "h_out", 3: "w_out"}},
            opset=args.opset,
            fp16=args.fp16,
            weight_note=note,
        )


if __name__ == "__main__":
    main()
