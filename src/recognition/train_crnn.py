"""Train CRNN with CTC loss."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognition.alphabet import decode, num_classes
from src.recognition.crnn import CRNN
from src.recognition.dataset import OCRDataset, ocr_collate
from src.recognition.metrics import summarize_metrics
from src.utils.logger import setup_logger
from src.utils.seed import set_seed


def greedy_decode_batch(logits: torch.Tensor) -> list[str]:
    """Greedy decode CRNN logits into strings."""
    indices = F.softmax(logits, dim=2).argmax(dim=2).detach().cpu()
    preds = []
    for b in range(indices.size(1)):
        preds.append(decode(indices[:, b].tolist()))
    return preds


def run_epoch(
    model: CRNN,
    loader: DataLoader,
    criterion: nn.CTCLoss,
    device: str,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, dict[str, float]]:
    """Run one training or validation epoch."""
    train_mode = optimizer is not None
    model.train(train_mode)
    total_loss = 0.0
    preds_all: list[str] = []
    labels_all: list[str] = []

    for images, targets, target_lengths, labels in loader:
        images = images.to(device)
        targets = targets.to(device)
        target_lengths = target_lengths.to(device)
        logits = model(images)
        log_probs = logits.log_softmax(2)
        input_lengths = torch.full((images.size(0),), logits.size(0), dtype=torch.long, device=device)
        loss = criterion(log_probs, targets, input_lengths, target_lengths)

        if train_mode:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        total_loss += float(loss.item()) * images.size(0)
        preds_all.extend(greedy_decode_batch(logits))
        labels_all.extend(labels)

    metrics = summarize_metrics(preds_all, labels_all)
    return total_loss / max(1, len(loader.dataset)), metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CRNN OCR baseline.")
    parser.add_argument("--train-label", type=Path, default=Path("outputs/crops/train_labels.txt"))
    parser.add_argument("--val-label", type=Path, default=Path("outputs/crops/val_labels.txt"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("outputs/best_crnn.pth"))
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    logger = setup_logger("train_crnn")
    device = args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    logger.info("Using device: %s", device)

    train_set = OCRDataset(args.train_label, augment=not args.no_augment)
    val_set = OCRDataset(args.val_label, augment=False)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=ocr_collate,
        pin_memory=device.startswith("cuda"),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=ocr_collate,
        pin_memory=device.startswith("cuda"),
    )

    model = CRNN(num_classes=num_classes()).to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    best_plate_acc = -1.0
    best_cer = 10.0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        train_loss, train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_metrics = run_epoch(model, val_loader, criterion, device)
        scheduler.step()

        logger.info(
            "Epoch %03d/%03d train_loss=%.4f val_loss=%.4f val_char_acc=%.4f val_plate_acc=%.4f val_cer=%.4f",
            epoch,
            args.epochs,
            train_loss,
            val_loss,
            val_metrics["char_accuracy"],
            val_metrics["plate_accuracy"],
            val_metrics["cer"],
        )

        improved = val_metrics["plate_accuracy"] > best_plate_acc or (
            val_metrics["plate_accuracy"] == best_plate_acc and val_metrics["cer"] < best_cer
        )
        if improved:
            best_plate_acc = val_metrics["plate_accuracy"]
            best_cer = val_metrics["cer"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                    "train_metrics": train_metrics,
                },
                args.output,
            )
            logger.info("Saved best checkpoint to %s", args.output)


if __name__ == "__main__":
    main()

