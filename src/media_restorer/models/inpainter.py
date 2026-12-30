"""Model B: Fast Fourier Convolution U-Net (FFC-UNet) Inpainter & Depixelator.

Inspired by LaMa, spectral convolutions provide an immediate image-wide receptive field
so the network can reconstruct textures, lineart, and shading across large masks without
needing a heavy diffusion backbone. Safe for ROCm bfloat16/float16 by running rfft2/irfft2
in float32 internally.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralTransform(nn.Module):
    """Global 2D real-FFT spectral convolution branch."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv_pre = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=1, bias=False),
            nn.GroupNorm(min(8, channels // 2), channels // 2),
            nn.SiLU(inplace=True),
        )
        # Real + Imag stacked along channel dim -> channels // 2 * 2 = channels
        self.fu_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(min(8, channels), channels),
            nn.SiLU(inplace=True),
        )
        self.conv_post = nn.Conv2d(channels // 2, channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        h_feat = self.conv_pre(x)
        _, c, h, w = h_feat.shape

        # PyTorch FFT requires float32 for ROCm/bf16 stability.
        fft = torch.fft.rfft2(h_feat.float(), norm="ortho")
        fft_cat = torch.cat([fft.real, fft.imag], dim=1).to(orig_dtype)
        fft_out = self.fu_conv(fft_cat).float()
        real, imag = torch.chunk(fft_out, 2, dim=1)
        spec = torch.complex(real, imag)
        inv = torch.fft.irfft2(spec, s=(h, w), norm="ortho").to(orig_dtype)
        return self.conv_post(inv)


class DilatedContextTransform(nn.Module):
    """ONNX/MIGraphX-friendly global context branch (no complex FFT ops).

    Combines multi-scale dilated depthwise convolutions with image-wide pooled gating
    so the inpainter keeps a wide receptive field while exporting cleanly to ONNX opset 17+.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.dw_d2 = nn.Conv2d(channels, channels, kernel_size=3, padding=2, dilation=2, groups=channels, bias=False)
        self.dw_d4 = nn.Conv2d(channels, channels, kernel_size=3, padding=4, dilation=4, groups=channels, bias=False)
        self.global_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.GroupNorm(min(8, channels), channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(torch.cat([self.dw_d2(x), self.dw_d4(x)], dim=1))
        return h * self.global_gate(x)


class FFCResBlock(nn.Module):
    """Residual block combining local 3x3 convolutions with global FFT or ONNX-safe context."""

    def __init__(self, channels: int, onnx_safe: bool = False) -> None:
        super().__init__()
        half = channels // 2
        self.local_branch = nn.Sequential(
            nn.Conv2d(half, half, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, half), half),
            nn.SiLU(inplace=True),
            nn.Conv2d(half, half, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, half), half),
        )
        global_op = DilatedContextTransform(half) if onnx_safe else SpectralTransform(half)
        self.global_branch = nn.Sequential(
            global_op,
            nn.GroupNorm(min(8, half), half),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(min(8, channels), channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_loc, x_glb = torch.chunk(x, 2, dim=1)
        y_loc = self.local_branch(x_loc)
        y_glb = self.global_branch(x_glb)
        out = self.fuse(torch.cat([y_loc, y_glb], dim=1))
        return self.act(x + out)


class FFCInpainter(nn.Module):
    """4-channel [R, G, B, Mask] -> 3-channel RGB restoration/depixelation network."""

    def __init__(self, base_channels: int = 48, num_ffc_blocks: int = 6, onnx_safe: bool = False) -> None:
        super().__init__()
        c = base_channels
        self.onnx_safe = onnx_safe

        self.stem = nn.Sequential(
            nn.Conv2d(4, c, kernel_size=7, padding=3, padding_mode="reflect", bias=False),
            nn.GroupNorm(min(8, c), c),
            nn.SiLU(inplace=True),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(c, c * 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(min(8, c * 2), c * 2),
            nn.SiLU(inplace=True),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(c * 2, c * 4, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(min(8, c * 4), c * 4),
            nn.SiLU(inplace=True),
        )

        self.middle = nn.Sequential(*[FFCResBlock(c * 4, onnx_safe=onnx_safe) for _ in range(num_ffc_blocks)])

        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(c * 4, c * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.GroupNorm(min(8, c * 2), c * 2),
            nn.SiLU(inplace=True),
        )
        self.fuse1 = nn.Sequential(
            nn.Conv2d(c * 4, c * 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, c * 2), c * 2),
            nn.SiLU(inplace=True),
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(c * 2, c, kernel_size=4, stride=2, padding=1, bias=False),
            nn.GroupNorm(min(8, c), c),
            nn.SiLU(inplace=True),
        )
        self.fuse2 = nn.Sequential(
            nn.Conv2d(c * 2, c, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, c), c),
            nn.SiLU(inplace=True),
        )
        self.head = nn.Conv2d(c, 3, kernel_size=7, padding=3, padding_mode="reflect")
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(
        self,
        rgb: torch.Tensor,
        mask: torch.Tensor,
        preserve_mosaic_hint: bool = True,
    ) -> torch.Tensor:
        """Reconstruct masked pixels in [0, 1].

        When preserve_mosaic_hint=True, blurred low-frequency RGB under the mask is kept
        as input and residual base so mosaic color/lighting guides reconstruction.
        """
        hint = F.avg_pool2d(F.pad(rgb, (4, 4, 4, 4), mode="reflect"), kernel_size=9, stride=1)
        hint = F.avg_pool2d(F.pad(hint, (4, 4, 4, 4), mode="reflect"), kernel_size=9, stride=1)
        if preserve_mosaic_hint:
            masked_rgb = rgb * (1.0 - mask) + hint * mask
        else:
            masked_rgb = rgb * (1.0 - mask)

        inp = torch.cat([masked_rgb, mask], dim=1)
        s0 = self.stem(inp)
        s1 = self.down1(s0)
        s2 = self.down2(s1)

        m = self.middle(s2)

        u1 = self.up1(m)
        if not torch.jit.is_tracing() and u1.shape[-2:] != s1.shape[-2:]:
            u1 = F.interpolate(u1, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.fuse1(torch.cat([u1, s1], dim=1))

        u2 = self.up2(u1)
        if not torch.jit.is_tracing() and u2.shape[-2:] != s0.shape[-2:]:
            u2 = F.interpolate(u2, size=s0.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.fuse2(torch.cat([u2, s0], dim=1))

        pred = (hint + torch.tanh(self.head(u2))).clamp(0.0, 1.0)
        # Preserve unmasked pixels verbatim.
        return rgb * (1.0 - mask) + pred * mask
