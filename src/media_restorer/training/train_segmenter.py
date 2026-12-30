"""Train Model A (FrequencyAwareSegmenter) on 16 GB ROCm VRAM."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from media_restorer.config import load_config
from media_restorer.data.dataset import OcclusionRestorationDataset
from media_restorer.models.losses import SegmentationLoss
from media_restorer.models.segmenter import FrequencyAwareSegmenter
from media_restorer.utils.device import autocast_context, describe_device, resolve_device, resolve_dtype


def train(data_dir: Path, output_dir: Path, config_path: Path | None) -> None:
    cfg = load_config(config_path)
    tcfg = cfg.training.segmenter
    device = resolve_device(cfg.runtime.device)
    dtype = resolve_dtype(cfg.runtime.dtype, device)
    print(f"[TrainSegmenter] Device: {describe_device(device)} | dtype={dtype}")

    torch.manual_seed(cfg.runtime.seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = OcclusionRestorationDataset(data_dir, cfg.degradation)
    loader = DataLoader(
        dataset,
        batch_size=tcfg.batch_size,
        shuffle=True,
        num_workers=cfg.runtime.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    model = FrequencyAwareSegmenter(base_channels=cfg.segmenter.base_channels).to(device)
    criterion = SegmentationLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tcfg.epochs)
    use_scaler = device.type == "cuda" and dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    for epoch in range(1, tcfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        pbar = tqdm(loader, desc=f"Epoch {epoch}/{tcfg.epochs}", leave=False)

        for step, batch in enumerate(pbar, start=1):
            degraded = batch["degraded"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)

            with autocast_context(device, dtype):
                logits = model(degraded)
                loss = criterion(logits, mask) / tcfg.grad_accum

            scaler.scale(loss).backward()

            if step % tcfg.grad_accum == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running_loss += loss.item() * tcfg.grad_accum
            pbar.set_postfix(loss=f"{running_loss / step:.4f}")

        scheduler.step()
        avg_loss = running_loss / max(1, len(loader))
        print(f"Epoch {epoch:03d}/{tcfg.epochs:03d} | seg_loss={avg_loss:.4f} | lr={scheduler.get_last_lr()[0]:.2e}")

        if epoch % tcfg.save_every == 0 or epoch == tcfg.epochs:
            ckpt = output_dir / f"segmenter_epoch_{epoch:03d}.pt"
            torch.save({"epoch": epoch, "model": model.state_dict()}, ckpt)
            torch.save({"epoch": epoch, "model": model.state_dict()}, output_dir / "segmenter_latest.pt")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Model A: Frequency-Aware Occlusion Segmenter")
    parser.add_argument("--data-dir", type=Path, required=True, help="Folder of clean HR images")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/segmenter"))
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    train(args.data_dir, args.output_dir, args.config)


if __name__ == "__main__":
    main()
