"""Model C: Compact SPAN-Inspired Upscaler + optional Spandrel off-the-shelf loader.

CompactSPANUpscaler uses parameter-free sigmoid attention (inspired by SPAN) with
PixelShuffle upsampling, giving sharp 2D lineart and natural photographic texture
at high FPS on 16 GB ROCm GPUs.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class SPABlock(nn.Module):
    """Swift Parameter-free Attention residual block."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.c2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.c3 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out1 = self.act(self.c1(x))
        out2 = self.act(self.c2(out1))
        out3 = self.c3(out2)
        # Parameter-free symmetric attention gating
        attn = torch.sigmoid(out3) - 0.5
        return (out3 + x) * (1.0 + attn)


class CompactSPANUpscaler(nn.Module):
    """Lightweight feed-forward super-resolution model (2x or 4x) for stills and video."""

    def __init__(self, scale: int = 4, num_channels: int = 48, num_blocks: int = 6) -> None:
        super().__init__()
        if scale not in (2, 4):
            raise ValueError(f"Unsupported scale={scale}; expected 2 or 4.")
        self.scale = scale

        self.head = nn.Conv2d(3, num_channels, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList([SPABlock(num_channels) for _ in range(num_blocks)])
        self.trunk_fuse = nn.Conv2d(num_channels * 2, num_channels, kernel_size=1)

        # PixelShuffle upsampler (zero-initialized so baseline starts as clean bicubic)
        up_conv = nn.Conv2d(num_channels, 3 * (scale * scale), kernel_size=3, padding=1)
        nn.init.zeros_(up_conv.weight)
        nn.init.zeros_(up_conv.bias)
        self.upsample = nn.Sequential(
            up_conv,
            nn.PixelShuffle(scale),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Upscale RGB tensor [B, 3, H, W] in [0, 1] -> [B, 3, H*scale, W*scale]."""
        feat0 = self.head(x)
        h = feat0
        for blk in self.blocks:
            h = blk(h)
        fused = self.trunk_fuse(torch.cat([h, feat0], dim=1))
        residual = self.upsample(fused)
        base = F.interpolate(x, scale_factor=float(self.scale), mode="bicubic", align_corners=False)
        return (base + residual).clamp(0.0, 1.0)


def load_upscaler_model(
    scale: int,
    num_channels: int,
    num_blocks: int,
    weights: str | Path | None = None,
    spandrel_weights: str | Path | None = None,
    device: torch.device | str = "cpu",
) -> tuple[nn.Module, int]:
    """Load either an off-the-shelf Spandrel model or our custom CompactSPANUpscaler.

    Returns (model_in_eval_mode, actual_scale).
    """
    if spandrel_weights:
        try:
            import spandrel  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "spandrel is required to load spandrel_weights. Install with: pip install spandrel"
            ) from exc
        descriptor = spandrel.ModelLoader().load_from_file(str(spandrel_weights))
        model = descriptor.model.to(device).eval()
        return model, int(descriptor.scale)

    model = CompactSPANUpscaler(scale=scale, num_channels=num_channels, num_blocks=num_blocks)
    if weights:
        state = torch.load(str(weights), map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state)
    return model.to(device).eval(), scale
