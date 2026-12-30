"""Two-stage trainer for Model C (CompactSPANUpscaler) on 16 GB ROCm VRAM.

Stage 1: PSNR warmup with Charbonnier loss (locks in crisp geometry and 2D lineart).
Stage 2: Perceptual (LPIPS) + PatchGAN fine-tuning (recovers realistic micro-texture).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from media_restorer.config import load_config
from media_restorer.data.dataset import SuperResolutionDataset
from media_restorer.models.losses import (
    CharbonnierLoss,
    PatchGANDiscriminator,
    build_lpips_metric,
    hinge_d_loss,
    hinge_g_loss,
)
from media_restorer.models.upscaler import CompactSPANUpscaler
from media_restorer.utils.device import autocast_context, describe_device, resolve_device, resolve_dtype


def train(data_dir: Path, output_dir: Path, config_path: Path | None) -> None:
    cfg = load_config(config_path)
    tcfg = cfg.training.upscaler
    device = resolve_device(cfg.runtime.device)
    dtype = resolve_dtype(cfg.runtime.dtype, device)
    print(f"[TrainUpscaler] Device: {describe_device(device)} | dtype={dtype} | scale={cfg.upscaler.scale}x")

    torch.manual_seed(cfg.runtime.seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = SuperResolutionDataset(
        data_dir,
        cfg.degradation,
        scale=cfg.upscaler.scale,
        lr_patch_size=tcfg.lr_patch_size,
    )
    loader = DataLoader(
        dataset,
        batch_size=tcfg.batch_size,
        shuffle=True,
        num_workers=cfg.runtime.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    gen = CompactSPANUpscaler(
        scale=cfg.upscaler.scale,
        num_channels=cfg.upscaler.num_channels,
        num_blocks=cfg.upscaler.num_blocks,
    ).to(device)
    disc = PatchGANDiscriminator(in_channels=3, base_channels=48).to(device)
    charb_fn = CharbonnierLoss()
    lpips_fn = build_lpips_metric(device)

    opt_g = torch.optim.AdamW(gen.parameters(), lr=tcfg.lr_g, betas=(0.9, 0.99))
    opt_d = torch.optim.AdamW(disc.parameters(), lr=tcfg.lr_d, betas=(0.5, 0.999))
    use_scaler = device.type == "cuda" and dtype == torch.float16
    scaler_g = torch.amp.GradScaler("cuda", enabled=use_scaler)
    scaler_d = torch.amp.GradScaler("cuda", enabled=use_scaler)

    total_epochs = tcfg.psnr_epochs + tcfg.gan_epochs

    for epoch in range(1, total_epochs + 1):
        is_gan_stage = epoch > tcfg.psnr_epochs
        stage_tag = "GAN" if is_gan_stage else "PSNR"
        gen.train()
        disc.train()
        opt_g.zero_grad(set_to_none=True)
        opt_d.zero_grad(set_to_none=True)

        g_sum, d_sum = 0.0, 0.0
        pbar = tqdm(loader, desc=f"[{stage_tag}] Epoch {epoch}/{total_epochs}", leave=False)

        for step, batch in enumerate(pbar, start=1):
            lr_img = batch["lr"].to(device, non_blocking=True)
            hr_img = batch["hr"].to(device, non_blocking=True)

            if is_gan_stage:
                with autocast_context(device, dtype):
                    with torch.no_grad():
                        sr_detached = gen(lr_img)
                    loss_d = hinge_d_loss(disc(hr_img), disc(sr_detached)) / tcfg.grad_accum
                scaler_d.scale(loss_d).backward()
                if step % tcfg.grad_accum == 0 or step == len(loader):
                    scaler_d.step(opt_d)
                    scaler_d.update()
                    opt_d.zero_grad(set_to_none=True)
                d_sum += loss_d.item() * tcfg.grad_accum

            with autocast_context(device, dtype):
                sr_img = gen(lr_img)
                loss_g = charb_fn(sr_img, hr_img)
                if is_gan_stage:
                    loss_g = loss_g + 0.04 * hinge_g_loss(disc(sr_img))
                    if lpips_fn is not None:
                        loss_g = loss_g + 0.15 * lpips_fn(sr_img.float() * 2.0 - 1.0, hr_img.float() * 2.0 - 1.0).mean()
                loss_g = loss_g / tcfg.grad_accum

            scaler_g.scale(loss_g).backward()
            if step % tcfg.grad_accum == 0 or step == len(loader):
                scaler_g.unscale_(opt_g)
                torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
                scaler_g.step(opt_g)
                scaler_g.update()
                opt_g.zero_grad(set_to_none=True)

            g_sum += loss_g.item() * tcfg.grad_accum
            pbar.set_postfix(g=f"{g_sum / step:.4f}", d=f"{d_sum / step:.4f}" if is_gan_stage else "-")

        n = max(1, len(loader))
        print(f"[{stage_tag}] Epoch {epoch:03d}/{total_epochs:03d} | g_loss={g_sum / n:.4f} | d_loss={d_sum / n:.4f}")

        if epoch % tcfg.save_every == 0 or epoch == tcfg.psnr_epochs or epoch == total_epochs:
            payload = {"epoch": epoch, "stage": stage_tag, "scale": cfg.upscaler.scale, "model": gen.state_dict()}
            torch.save(payload, output_dir / f"upscaler_{stage_tag.lower()}_epoch_{epoch:03d}.pt")
            torch.save(payload, output_dir / "upscaler_latest.pt")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Model C: Compact SPAN Upscaler")
    parser.add_argument("--data-dir", type=Path, required=True, help="Folder of clean HR images")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/upscaler"))
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    train(args.data_dir, args.output_dir, args.config)


if __name__ == "__main__":
    main()
