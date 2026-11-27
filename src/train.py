"""Training and evaluation script for the pneumonia detector."""

import argparse
import random
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support
from torch.optim import Adam
from torch.utils.data import DataLoader

from src.data_loader import compute_pos_weight, get_dataloaders
from src.model import build_model, freeze_backbone


def get_device() -> torch.device:
    """Use CUDA when available, otherwise fall back to CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = 42) -> None:
    """Make runs reasonably reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Run one training epoch and return the mean loss."""
    model.train()
    running_loss = 0.0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.float().unsqueeze(1).to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        total += images.size(0)
    return running_loss / max(total, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate the model and return loss, accuracy, precision, recall, F1."""
    model.eval()
    running_loss = 0.0
    total = 0
    all_preds = []
    all_labels = []
    for images, labels in loader:
        images = images.to(device)
        targets = labels.float().unsqueeze(1).to(device)

        logits = model(images)
        loss = criterion(logits, targets)
        running_loss += loss.item() * images.size(0)
        total += images.size(0)

        preds = (torch.sigmoid(logits) >= 0.5).long().squeeze(1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.tolist())

    if total == 0:
        return {"loss": 0.0, "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="binary", pos_label=1, zero_division=0
    )
    accuracy = float(np.mean(np.array(all_preds) == np.array(all_labels)))
    return {
        "loss": running_loss / total,
        "accuracy": accuracy,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def train(
    data_dir: str,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 1e-4,
    output_path: str = "models/pneumonia_mobilenetv2.pth",
    freeze: bool = False,
    seed: int = 42,
) -> nn.Module:
    """Full training loop. Saves the best checkpoint (lowest val loss)."""
    set_seed(seed)
    device = get_device()
    print(f"Using device: {device}")

    train_loader, val_loader, test_loader = get_dataloaders(data_dir, batch_size)

    model = build_model(pretrained=True)
    if freeze:
        freeze_backbone(model)
    model.to(device)

    pos_weight = compute_pos_weight(train_loader.dataset).to(device)
    print(f"pos_weight (n_normal / n_pneumonia): {pos_weight.item():.4f}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = Adam((p for p in model.parameters() if p.requires_grad), lr=lr)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val = evaluate(model, val_loader, criterion, device)
        print(
            f"Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val['loss']:.4f} | val_acc={val['accuracy']:.4f} | "
            f"val_recall={val['recall']:.4f}"
        )
        if val["loss"] < best_val_loss:
            best_val_loss = val["loss"]
            torch.save(model.state_dict(), out_file)
            print(f"  Saved best model to {out_file}")

    if out_file.exists():
        model.load_state_dict(torch.load(out_file, map_location=device))
    test = evaluate(model, test_loader, criterion, device)
    print(
        "Test | "
        + " | ".join(f"{k}={v:.4f}" for k, v in test.items())
    )
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train pneumonia detector.")
    parser.add_argument("--data-dir", type=str, default="data/chest_xray")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--output", type=str, default="models/pneumonia_mobilenetv2.pth")
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        output_path=args.output,
        freeze=args.freeze_backbone,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()