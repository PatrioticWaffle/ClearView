"""Model A: Frequency-Aware Occlusion Segmenter.

Augments RGB inputs on-GPU with:
  1. High-pass luminance residual (highlights abrupt mosaic/bar discontinuities)
  2. Sobel grid gradient magnitude (exposes periodic mosaic block boundaries)
before feeding a compact residual U-Net (~8-12M params at base_channels=32).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrequencyFeatureExtractor(nn.Module):
    """Fixed GPU-side frequency & grid-edge filter bank appended to RGB."""

    def __init__(self) -> None:
        super().__init__()
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
        sobel_y = sobel_x.transpose(2, 3).contiguous()
        blur = torch.ones((1, 1, 5, 5)) / 25.0
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)
        self.register_buffer("blur", blur)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        # Luminance channel [B, 1, H, W]
        luma = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
        smooth = F.conv2d(F.pad(luma, (2, 2, 2, 2), mode="reflect"), self.blur.to(rgb.dtype))
        high_pass = (luma - smooth).abs()

        gx = F.conv2d(F.pad(luma, (1, 1, 1, 1), mode="reflect"), self.sobel_x.to(rgb.dtype))
        gy = F.conv2d(F.pad(luma, (1, 1, 1, 1), mode="reflect"), self.sobel_y.to(rgb.dtype))
        edge_mag = torch.sqrt(gx * gx + gy * gy + 1e-6)
        return torch.cat([rgb, high_pass, edge_mag], dim=1)


class ResConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        groups = min(8, out_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.act = nn.SiLU(inplace=True)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act(h + self.skip(x))


class FrequencyAwareSegmenter(nn.Module):
    """5-channel (RGB + HighPass + Sobel) residual U-Net predicting occlusion mask logits."""

    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        c = base_channels
        self.freq = FrequencyFeatureExtractor()

        self.enc1 = ResConvBlock(5, c)
        self.enc2 = ResConvBlock(c, c * 2)
        self.enc3 = ResConvBlock(c * 2, c * 4)
        self.enc4 = ResConvBlock(c * 4, c * 8)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = nn.Sequential(
            ResConvBlock(c * 8, c * 8),
            ResConvBlock(c * 8, c * 8),
        )

        self.up4 = nn.ConvTranspose2d(c * 8, c * 4, kernel_size=2, stride=2)
        self.dec4 = ResConvBlock(c * 8, c * 4)
        self.up3 = nn.ConvTranspose2d(c * 4, c * 2, kernel_size=2, stride=2)
        self.dec3 = ResConvBlock(c * 4, c * 2)
        self.up2 = nn.ConvTranspose2d(c * 2, c, kernel_size=2, stride=2)
        self.dec2 = ResConvBlock(c * 2, c)

        self.head = nn.Conv2d(c, 1, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, -3.5)

    @staticmethod
    def _align_and_cat(up: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if not torch.jit.is_tracing() and up.shape[-2:] != skip.shape[-2:]:
            up = F.interpolate(up, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([up, skip], dim=1)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        """Return mask logits [B, 1, H, W] for input RGB tensor in [0, 1]."""
        x = self.freq(rgb)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(e4)
        d4 = self.dec4(self._align_and_cat(self.up4(b), e3))
        d3 = self.dec3(self._align_and_cat(self.up3(d4), e2))
        d2 = self.dec2(self._align_and_cat(self.up2(d3), e1))
        return self.head(d2)
