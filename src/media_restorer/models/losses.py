"""Loss functions and PatchGAN discriminator for Models A, B, and C."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SegmentationLoss(nn.Module):
    """Combined BCE + Soft Dice loss to handle small or sparse occlusion masks cleanly."""

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target)
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        inter = (probs * target).sum(dim=dims)
        denom = probs.sum(dim=dims) + target.sum(dim=dims)
        dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
        return self.bce_weight * bce + self.dice_weight * dice.mean()


class CharbonnierLoss(nn.Module):
    """Smooth L1-like loss preferred for super-resolution PSNR warmup."""

    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        self.eps_sq = eps * eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        return torch.sqrt(diff * diff + self.eps_sq).mean()


class MaskedL1Loss(nn.Module):
    """Upweights pixel error inside the masked region while still stabilizing borders."""

    def __init__(self, hole_weight: float = 6.0, valid_weight: float = 1.0) -> None:
        super().__init__()
        self.hole_weight = hole_weight
        self.valid_weight = valid_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        err = (pred - target).abs()
        hole_loss = (err * mask).sum() / (mask.sum() * pred.shape[1] + 1e-6)
        valid_mask = 1.0 - mask
        valid_loss = (err * valid_mask).sum() / (valid_mask.sum() * pred.shape[1] + 1e-6)
        return self.hole_weight * hole_loss + self.valid_weight * valid_loss


class PatchGANDiscriminator(nn.Module):
    """Lightweight Spectral-Normalized PatchGAN discriminator for Inpainter & Upscaler Stage 2."""

    def __init__(self, in_channels: int = 3, base_channels: int = 48) -> None:
        super().__init__()
        sn = nn.utils.spectral_norm
        c = base_channels
        self.net = nn.Sequential(
            sn(nn.Conv2d(in_channels, c, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(c, c * 2, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(c * 2, c * 4, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(c * 4, c * 4, kernel_size=4, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(c * 4, 1, kernel_size=4, stride=1, padding=1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def hinge_d_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    return 0.5 * (F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean())


def hinge_g_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    return -fake_logits.mean()


def build_lpips_metric(device: torch.device) -> nn.Module | None:
    """Optionally load LPIPS perceptual loss if installed."""
    try:
        import lpips  # type: ignore
    except ImportError:
        return None
    metric = lpips.LPIPS(net="vgg").to(device).eval()
    for p in metric.parameters():
        p.requires_grad_(False)
    return metric
