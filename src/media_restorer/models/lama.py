"""Load big-LaMa (Suvorov et al., "Resolution-robust Large Mask Inpainting with Fourier Convolutions").

The weights are a plain safetensors state dict of the LaMa generator (see scripts/download_models.py).
Its keys carry a ``generator.`` prefix; spandrel's LaMa architecture expects ``model.``, so the prefix
is rewritten and spandrel's own detection builds the network.

The returned module is called as ``model(image, mask)`` with ``image`` [B, 3, H, W] in [0, 1] and
``mask`` [B, 1, H, W] where 1 marks pixels to fill. It blanks masked pixels itself and returns the
input unchanged outside the mask. H and W must be multiples of 8.
"""

from __future__ import annotations

import contextlib
import io
import sys
import warnings
from pathlib import Path

import torch
from torch import nn

LAMA_SIZE_MULTIPLE = 8


def _rename_keys(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if k.startswith("generator."):
            k = "model." + k[len("generator."):]
        out[k] = v
    return out


def load_lama(path: str | Path, device: torch.device | str = "cpu") -> nn.Module:
    """Load a LaMa generator from ``.safetensors`` (or a plain ``.pth`` state dict) in eval mode."""
    import spandrel

    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path))
    else:
        state = torch.load(str(path), map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]

    descriptor = spandrel.ModelLoader().load_from_state_dict(_rename_keys(state))
    if descriptor.architecture.id != "LaMa":
        raise ValueError(f"{path} is a {descriptor.architecture.name} model, not LaMa")
    return descriptor.model.to(device).eval()


def onnx_safe_irfftn(input, s=None, dim=(-2, -1), norm=None):
    """Drop-in for ``torch.fft.irfftn`` over the last two dims, used only while exporting LaMa to ONNX.

    The ONNX exporter writes irfftn as a one-sided *inverse* DFT, which ONNX Runtime 1.22 (the newest
    AMD ROCm build) rejects ("is_onesided and inverse attributes cannot be enabled at the same time").
    This rebuilds the full spectrum from Hermitian symmetry and runs an ordinary inverse DFT instead.
    It works on the real view [..., H, W//2+1, 2] because the exporter cannot read shapes off complex
    tensors. Matches torch.fft.irfftn to float rounding for any H, W >= 3.
    """
    assert tuple(dim) == (-2, -1), dim
    _, w = s
    xr = torch.view_as_real(input)
    # The one-sided spectrum has W//2 + 1 columns; derive that from W rather than reading it off the
    # tensor (the exporter can't take sizes of the complex FFT output). Columns 1 .. W - (W//2+1).
    tail = xr[..., 1 : w - w // 2, :]
    torch._check(tail.shape[-2] > 0)  # true for W >= 3; lets torch.export prove the slice is non-empty
    tail = torch.flip(tail, dims=(-2,))                                  # k2 -> W - k2
    tail = torch.roll(torch.flip(tail, dims=(-3,)), shifts=1, dims=-3)  # k1 -> (-k1) mod H
    tail = torch.stack([tail[..., 0], -tail[..., 1]], dim=-1)            # complex conjugate
    full = torch.cat([xr, tail], dim=-2).contiguous()
    return torch.fft.ifftn(torch.view_as_complex(full), dim=(-2, -1), norm=norm).real


class LamaOnnxWrapper(nn.Module):
    """LaMa with the mask grown by 2 px, matching InpainterStage (covers resize bleed at the mask edge)."""

    def __init__(self, lama: nn.Module) -> None:
        super().__init__()
        self.lama = lama

    def forward(self, rgb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.lama(rgb, nn.functional.max_pool2d(mask, 5, 1, 2))


def export_lama_onnx(weights: str | Path, out_path: str | Path, opset: int = 18) -> None:
    """Export LaMa to a single-file ONNX model with inputs ``rgb``/``mask`` and output ``restored``.

    Height and width are dynamic in multiples of 16 from 64 to 2048 (ClearView Native's ROI sizes);
    the exporter cannot prove the FFT shapes valid for arbitrary sizes. Always float32: torch.fft on GPU
    only supports power-of-two sizes in half precision.
    """
    model = LamaOnnxWrapper(load_lama(weights)).eval()
    rgb = torch.rand(1, 3, 256, 256)
    mask = torch.zeros(1, 1, 256, 256)
    mask[..., 96:160, 96:160] = 1.0
    h = 16 * torch.export.Dim("h16", min=4, max=128)
    w = 16 * torch.export.Dim("w16", min=4, max=128)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    original = torch.fft.irfftn
    torch.fft.irfftn = onnx_safe_irfftn
    try:
        with torch.inference_mode():
            # torch.onnx.export first tries a non-strict trace, which fails on LaMa's FFT shapes and
            # prints the whole graph before it falls back to strict mode, which works. Keep that
            # output to show only if the export really fails.
            log = io.StringIO()
            try:
                with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    torch.onnx.export(
                        model,
                        (rgb, mask),
                        str(out_path),
                        input_names=["rgb", "mask"],
                        output_names=["restored"],
                        dynamic_shapes=({2: h, 3: w}, {2: h, 3: w}),
                        opset_version=opset,
                        dynamo=True,
                        external_data=False,
                        verbose=False,
                    )
            except Exception:
                sys.stderr.write(log.getvalue())
                raise
    finally:
        torch.fft.irfftn = original
