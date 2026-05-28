"""Train CRNN with CTC loss."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recognition.alphabet import num_classes
from src.recognition.decoder import decode_batch
from src.recognition.crnn import CRNN
from src.recognition.dataset import OCRDataset, ocr_collate
from src.recognition.metrics import summarize_metrics
from src.utils.device import resolve_torch_device
from src.utils.logger import setup_logger
from src.utils.seed import set_seed


def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_distributed() else 0


def is_main_process() -> bool:
    return get_rank() == 0


def distributed_device(device_arg: str) -> tuple[str, int]:
    """Resolve the runtime device and local rank for single or multi-GPU training."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl")
            return f"cuda:{local_rank}", local_rank
        dist.init_process_group(backend="gloo")
        return "cpu", local_rank
    return resolve_torch_device(device_arg), local_rank


def gather_string_list(values: list[str]) -> list[str]:
    """Gather a string list from every rank."""
    if not is_distributed():
        return values
    gathered: list[list[str] | None] = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, values)
    merged: list[str] = []
    for part in gathered:
        if part:
            merged.extend(part)
    return merged


def run_epoch(
    model: CRNN,
    loader: DataLoader,
    criterion: nn.CTCLoss,
    device: str,
    optimizer: torch.optim.Optimizer | None = None,
    decode_method: str = "greedy",
    beam_width: int = 10,
    plate_mode: str = "generic",
) -> tuple[float, dict[str, float]]:
    """Run one training or validation epoch."""
    train_mode = optimizer is not None
    model.train(train_mode)
    total_loss = 0.0
    sample_count = 0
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
        sample_count += images.size(0)
        decoded = decode_batch(
            logits,
            method="greedy" if train_mode else decode_method,
            beam_width=beam_width,
            plate_mode=plate_mode,
        )
        preds_all.extend(item.text for item in decoded)
        labels_all.extend(labels)

    if is_distributed():
        stats = torch.tensor([total_loss, float(sample_count)], dtype=torch.float64, device=device)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        total_loss = float(stats[0].item())
        sample_count = int(stats[1].item())
        preds_all = gather_string_list(preds_all)
        labels_all = gather_string_list(labels_all)

    metrics = summarize_metrics(preds_all, labels_all)
    return total_loss / max(1, sample_count), metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CRNN OCR baseline.")
    parser.add_argument("--train-label", type=Path, nargs="+", default=[Path("outputs/crops/train_labels.txt")])
    parser.add_argument("--val-label", type=Path, nargs="+", default=[Path("outputs/crops/val_labels.txt")])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("outputs/best_crnn.pth"))
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-rank", type=int, default=int(os.environ.get("LOCAL_RANK", "0")))
    parser.add_argument("--img-width", type=int, default=224)
    parser.add_argument("--img-height", type=int, default=48)
    parser.add_argument("--decode-method", choices=("greedy", "beam"), default="beam")
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--plate-mode", choices=("generic", "green8"), default="generic")
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--early-stop-start", type=int, default=35)
    parser.add_argument("--early-stop-patience", type=int, default=5)
    args = parser.parse_args()

    set_seed(args.seed)
    logger = setup_logger("train_crnn")
    device, _ = distributed_device(args.device)
    main_process = is_main_process()
    if main_process:
        logger.info("Using device: %s", device)
        if is_distributed():
            logger.info("Distributed world size: %d", dist.get_world_size())
        logger.info("Train labels: %s", ", ".join(path.as_posix() for path in args.train_label))
        logger.info("Val labels: %s", ", ".join(path.as_posix() for path in args.val_label))
        logger.info(
            "OCR config: img=%dx%d decode=%s beam=%d plate_mode=%s hidden=%d dropout=%.2f",
            args.img_width,
            args.img_height,
            args.decode_method,
            args.beam_width,
            args.plate_mode,
            args.hidden_size,
            args.dropout,
        )

    img_size = (args.img_width, args.img_height)
    train_set = OCRDataset(args.train_label, img_size=img_size, augment=not args.no_augment)
    val_set = OCRDataset(args.val_label, img_size=img_size, augment=False)
    train_sampler = DistributedSampler(train_set, shuffle=True) if is_distributed() else None
    val_sampler = DistributedSampler(val_set, shuffle=False) if is_distributed() else None
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.num_workers,
        collate_fn=ocr_collate,
        pin_memory=device.startswith("cuda"),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=args.num_workers,
        collate_fn=ocr_collate,
        pin_memory=device.startswith("cuda"),
    )

    model = CRNN(
        num_classes=num_classes(),
        img_height=args.img_height,
        hidden_size=args.hidden_size,
        dropout=args.dropout,
    ).to(device)
    if is_distributed():
        model = DDP(model, device_ids=[args.local_rank] if device.startswith("cuda") else None)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    best_plate_acc = -1.0
    best_cer = 10.0
    epochs_without_improvement = 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        train_loss, train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            decode_method=args.decode_method,
            beam_width=args.beam_width,
            plate_mode=args.plate_mode,
        )
        scheduler.step()

        if main_process:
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
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if improved and main_process:
            best_plate_acc = val_metrics["plate_accuracy"]
            best_cer = val_metrics["cer"]
            state_dict = model.module.state_dict() if isinstance(model, DDP) else model.state_dict()
            torch.save(
                {
                    "model_state": state_dict,
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                    "train_metrics": train_metrics,
                    "model_args": {
                        "img_width": args.img_width,
                        "img_height": args.img_height,
                        "hidden_size": args.hidden_size,
                        "dropout": args.dropout,
                    },
                    "decode_method": args.decode_method,
                    "beam_width": args.beam_width,
                    "plate_mode": args.plate_mode,
                },
                args.output,
            )
            logger.info("Saved best checkpoint to %s", args.output)

        if is_distributed():
            best_tensor = torch.tensor(
                [best_plate_acc, best_cer, float(epochs_without_improvement)],
                dtype=torch.float64,
                device=device,
            )
            dist.broadcast(best_tensor, src=0)
            best_plate_acc = float(best_tensor[0].item())
            best_cer = float(best_tensor[1].item())
            epochs_without_improvement = int(best_tensor[2].item())

        should_stop = epoch >= args.early_stop_start and epochs_without_improvement >= args.early_stop_patience
        stop_tensor = torch.tensor([1 if should_stop else 0], dtype=torch.int64, device=device)
        if is_distributed():
            dist.broadcast(stop_tensor, src=0)
        should_stop = bool(stop_tensor.item())
        if should_stop:
            if main_process:
                logger.info(
                    "Early stopping at epoch %03d after %d epochs without validation improvement",
                    epoch,
                    epochs_without_improvement,
                )
            break

    if is_distributed():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
