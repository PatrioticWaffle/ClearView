"""Train Model B (FFCInpainter + PatchGAN) on 16 GB ROCm VRAM."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from media_restorer.config import load_config
from media_restorer.data.dataset import OcclusionRestorationDataset
from media_restorer.models.inpainter import FFCInpainter
from media_restorer.models.losses import (
    MaskedL1Loss,
    PatchGANDiscriminator,
    build_lpips_metric,
    hinge_d_loss,
    hinge_g_loss,
)
from media_restorer.utils.device import autocast_context, describe_device, resolve_device, resolve_dtype


def train(data_dir: Path, output_dir: Path, config_path: Path | None) -> None:
    cfg = load_config(config_path)
    tcfg = cfg.training.inpainter
    device = resolve_device(cfg.runtime.device)
    dtype = resolve_dtype(cfg.runtime.dtype, device)
    print(f"[TrainInpainter] Device: {describe_device(device)} | dtype={dtype}")

    torch.manual_seed(cfg.runtime.seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    # For inpainter training, keep clean_negative_prob=0 so every batch contains masked regions.
    deg_cfg = cfg.degradation
    deg_cfg.clean_negative_prob = 0.0
    dataset = OcclusionRestorationDataset(data_dir, deg_cfg)
    loader = DataLoader(
        dataset,
        batch_size=tcfg.batch_size,
        shuffle=True,
        num_workers=cfg.runtime.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    gen = FFCInpainter(
        base_channels=cfg.inpainter.base_channels,
        num_ffc_blocks=cfg.inpainter.num_ffc_blocks,
        onnx_safe=cfg.inpainter.onnx_safe,
    ).to(device)
    disc = PatchGANDiscriminator(in_channels=3, base_channels=48).to(device)
    lpips_fn = build_lpips_metric(device)
    l1_fn = MaskedL1Loss(hole_weight=6.0, valid_weight=1.0)

    opt_g = torch.optim.AdamW(gen.parameters(), lr=tcfg.lr_g, betas=(0.5, 0.999))
    opt_d = torch.optim.AdamW(disc.parameters(), lr=tcfg.lr_d, betas=(0.5, 0.999))
    use_scaler = device.type == "cuda" and dtype == torch.float16
    scaler_g = torch.amp.GradScaler("cuda", enabled=use_scaler)
    scaler_d = torch.amp.GradScaler("cuda", enabled=use_scaler)

    for epoch in range(1, tcfg.epochs + 1):
        gen.train()
        disc.train()
        opt_g.zero_grad(set_to_none=True)
        opt_d.zero_grad(set_to_none=True)
        g_sum, d_sum = 0.0, 0.0
        pbar = tqdm(loader, desc=f"Epoch {epoch}/{tcfg.epochs}", leave=False)

        for step, batch in enumerate(pbar, start=1):
            degraded = batch["degraded"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            clean = batch["clean"].to(device, non_blocking=True)

            # --- 1. Update Discriminator ---
            with autocast_context(device, dtype):
                with torch.no_grad():
                    fake_detached = gen(degraded, mask, preserve_mosaic_hint=cfg.inpainter.preserve_mosaic_hint)
                d_real = disc(clean)
                d_fake = disc(fake_detached)
                loss_d = hinge_d_loss(d_real, d_fake) / tcfg.grad_accum

            scaler_d.scale(loss_d).backward()
            if step % tcfg.grad_accum == 0 or step == len(loader):
                scaler_d.step(opt_d)
                scaler_d.update()
                opt_d.zero_grad(set_to_none=True)

            # --- 2. Update Generator ---
            with autocast_context(device, dtype):
                pred = gen(degraded, mask, preserve_mosaic_hint=cfg.inpainter.preserve_mosaic_hint)
                loss_pix = l1_fn(pred, clean, mask)
                loss_adv = hinge_g_loss(disc(pred)) * tcfg.gan_weight
                loss_g = loss_pix + loss_adv
                if lpips_fn is not None and tcfg.lpips_weight > 0:
                    # LPIPS expects inputs in [-1, 1]
                    loss_lpips = lpips_fn(pred.float() * 2.0 - 1.0, clean.float() * 2.0 - 1.0).mean()
                    loss_g = loss_g + tcfg.lpips_weight * loss_lpips
                loss_g = loss_g / tcfg.grad_accum

            scaler_g.scale(loss_g).backward()
            if step % tcfg.grad_accum == 0 or step == len(loader):
                scaler_g.unscale_(opt_g)
                torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
                scaler_g.step(opt_g)
                scaler_g.update()
                opt_g.zero_grad(set_to_none=True)

            g_sum += loss_g.item() * tcfg.grad_accum
            d_sum += loss_d.item() * tcfg.grad_accum
            pbar.set_postfix(g=f"{g_sum / step:.4f}", d=f"{d_sum / step:.4f}")

        n = max(1, len(loader))
        print(f"Epoch {epoch:03d}/{tcfg.epochs:03d} | g_loss={g_sum / n:.4f} | d_loss={d_sum / n:.4f}")

        if epoch % tcfg.save_every == 0 or epoch == tcfg.epochs:
            payload = {"epoch": epoch, "model": gen.state_dict(), "disc": disc.state_dict()}
            torch.save(payload, output_dir / f"inpainter_epoch_{epoch:03d}.pt")
            torch.save(payload, output_dir / "inpainter_latest.pt")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Model B: FFC-UNet Inpainter")
    parser.add_argument("--data-dir", type=Path, required=True, help="Folder of clean HR images")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/inpainter"))
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    train(args.data_dir, args.output_dir, args.config)


if __name__ == "__main__":
    main()
