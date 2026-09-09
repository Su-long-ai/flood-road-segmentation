from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from Dataset import FloodDataset
from modeling import build_model, save_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a binary road-flood segmentation model.")
    parser.add_argument("--dataset", type=Path, required=True, help="Prepared dataset root")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/flood"))
    parser.add_argument("--encoder", default="efficientnet-b4")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, criterion_bce, criterion_dice, device) -> float:
    model.eval()
    total = 0.0
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device).float().unsqueeze(1)
            outputs = model(images)
            total += (criterion_bce(outputs, masks) + criterion_dice(outputs, masks)).item()
    return total / max(1, len(loader))


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.learning_rate <= 0 or args.image_size <= 0:
        raise ValueError("epochs, batch-size, learning-rate and image-size must be positive")
    if args.workers < 0:
        raise ValueError("workers must be non-negative")

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = FloodDataset(args.dataset, split="train", image_size=args.image_size)
    val_dataset = FloodDataset(args.dataset, split="val", image_size=args.image_size)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
    )

    model = build_model(encoder_name=args.encoder, pretrained=True).to(device)
    criterion_bce = nn.BCEWithLogitsLoss()
    criterion_dice = smp.losses.DiceLoss(mode="binary")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    best_val = float("inf")
    checkpoint = args.output_dir / "best_model.pth"
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device).float().unsqueeze(1)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion_bce(outputs, masks) + criterion_dice(outputs, masks)
            loss.backward()
            optimizer.step()
            total += loss.item()
        scheduler.step()

        train_loss = total / max(1, len(train_loader))
        val_loss = evaluate(model, val_loader, criterion_bce, criterion_dice, device)
        print(f"epoch={epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(
                checkpoint,
                model,
                encoder_name=args.encoder,
                metadata={
                    "epoch": epoch,
                    "best_val_loss": best_val,
                    "image_size": args.image_size,
                    "seed": args.seed,
                },
            )

    print(f"best_val_loss={best_val:.4f} checkpoint={checkpoint}")


if __name__ == "__main__":
    main()
