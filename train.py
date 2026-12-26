import os
import csv
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, ConcatDataset, Subset, random_split
from dataset import OilSpillDataset
from model import MODELS, get_device
from tqdm import tqdm
import argparse


def bce_dice_loss(logits, targets, smooth=1e-6):
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits).view(-1)
    targets = targets.view(-1)
    inter = (probs * targets).sum()
    dice = 1.0 - (2.0 * inter + smooth) / (probs.sum() + targets.sum() + smooth)
    return bce + dice


def batch_confusion(preds, labels):
    preds = (torch.sigmoid(preds) > 0.5).bool().view(-1)
    labels = (labels > 0.5).bool().view(-1)
    tp = int((preds & labels).sum().item())
    fp = int((preds & ~labels).sum().item())
    fn = int((~preds & labels).sum().item())
    tn = int((~preds & ~labels).sum().item())
    return tp, fp, fn, tn


def metrics_from_counts(tp, fp, fn, tn, smooth=1e-6):
    accuracy = (tp + tn) / (tp + tn + fp + fn + smooth)
    precision = tp / (tp + fp + smooth)
    recall = tp / (tp + fn + smooth)
    specificity = tn / (tn + fp + smooth)
    f1 = 2 * (precision * recall) / (precision + recall + smooth)
    iou = tp / (tp + fp + fn + smooth)
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "iou": iou,
    }


def main():
    parser = argparse.ArgumentParser(description="Train SegNet on marine oil spill dataset")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--sensor", type=str, choices=["palsar", "sentinel", "both"], default="both", help="Sensor data to train on")
    parser.add_argument("--arch", type=str, choices=list(MODELS), default="segnet", help="Model architecture")
    parser.add_argument("--loss", type=str, choices=["bce", "bce_dice"], default="bce", help="Loss function")
    parser.add_argument("--augment", action="store_true", help="Enable random flips on training split")
    parser.add_argument("--val-split", type=float, default=0.1, help="Fraction of training data reserved for validation")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes")
    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device}")

    checkpoint_dir = "models/saved_models"
    plots_dir = os.path.join("outputs", "training_plots", args.arch)
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    history = {
        "epoch": [],
        "loss": [],
        "val_loss": [],
        "accuracy": [],
        "precision": [],
        "recall": [],
        "specificity": [],
        "f1": [],
        "iou": [],
        "val_f1": [],
        "val_iou": [],
        "lr": [],
    }

    model = MODELS[args.arch](in_channels=1, num_classes=1).to(device)
    use_amp = device.type == "cuda"
    if use_amp and torch.cuda.device_count() > 1:
        print(f"Using DataParallel on {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = bce_dice_loss if args.loss == "bce_dice" else nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)

    print("Loading training dataset...")
    sensors = ["palsar", "sentinel"] if args.sensor == "both" else [args.sensor]
    datasets = [OilSpillDataset(split="train", sensor=s) for s in sensors]
    full_dataset = ConcatDataset(datasets) if len(datasets) > 1 else datasets[0]

    val_size = int(len(full_dataset) * args.val_split)
    if val_size > 0:
        train_size = len(full_dataset) - val_size
        train_idx, val_idx = random_split(
            range(len(full_dataset)), [train_size, val_size],
            generator=torch.Generator().manual_seed(42),
        )
        aug_datasets = [OilSpillDataset(split="train", sensor=s, augment=args.augment) for s in sensors]
        aug_full = ConcatDataset(aug_datasets) if len(aug_datasets) > 1 else aug_datasets[0]
        train_dataset = Subset(aug_full, train_idx.indices)
        val_dataset = Subset(full_dataset, val_idx.indices)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=use_amp)
    else:
        aug_datasets = [OilSpillDataset(split="train", sensor=s, augment=args.augment) for s in sensors]
        train_dataset = ConcatDataset(aug_datasets) if len(aug_datasets) > 1 else aug_datasets[0]
        val_loader = None

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=use_amp)
    print(f"Training on {len(train_dataset)} samples, validating on {val_size} samples")

    best_loss = float('inf')
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        tp = fp = fn = tn = 0
        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch}/{args.epochs}')

        for images, masks in progress_bar:
            images, masks = images.to(device), masks.to(device)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            btp, bfp, bfn, btn = batch_confusion(outputs, masks)
            tp += btp; fp += bfp; fn += bfn; tn += btn
            progress_bar.set_postfix({'Loss': f'{loss.item():.4f}'})

        avg_loss = running_loss / len(train_loader)
        train_metrics = metrics_from_counts(tp, fp, fn, tn)

        if val_loader is not None:
            model.eval()
            val_running_loss = 0.0
            vtp = vfp = vfn = vtn = 0
            with torch.no_grad():
                for images, masks in val_loader:
                    images, masks = images.to(device), masks.to(device)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        outputs = model(images)
                        val_running_loss += criterion(outputs, masks).item()
                    btp, bfp, bfn, btn = batch_confusion(outputs, masks)
                    vtp += btp; vfp += bfp; vfn += bfn; vtn += btn
            val_loss = val_running_loss / len(val_loader)
            val_metrics = metrics_from_counts(vtp, vfp, vfn, vtn)
            monitor_loss = val_loss
        else:
            val_loss = float("nan")
            val_metrics = {"f1": float("nan"), "iou": float("nan")}
            monitor_loss = avg_loss

        scheduler.step(monitor_loss)
        print(f"Epoch [{epoch}/{args.epochs}] Train Loss: {avg_loss:.4f}, Val Loss: {val_loss:.4f}, "
              f"Accuracy: {train_metrics['accuracy']:.4f}, Precision: {train_metrics['precision']:.4f}, "
              f"Recall: {train_metrics['recall']:.4f}, Specificity: {train_metrics['specificity']:.4f}, "
              f"F1: {train_metrics['f1']:.4f}, IoU: {train_metrics['iou']:.4f}, "
              f"Val F1: {val_metrics['f1']:.4f}, Val IoU: {val_metrics['iou']:.4f}, "
              f"LR: {optimizer.param_groups[0]['lr']:.6f}")

        history["epoch"].append(epoch)
        history["loss"].append(avg_loss)
        history["val_loss"].append(val_loss)
        history["accuracy"].append(train_metrics["accuracy"])
        history["precision"].append(train_metrics["precision"])
        history["recall"].append(train_metrics["recall"])
        history["specificity"].append(train_metrics["specificity"])
        history["f1"].append(train_metrics["f1"])
        history["iou"].append(train_metrics["iou"])
        history["val_f1"].append(val_metrics["f1"])
        history["val_iou"].append(val_metrics["iou"])
        history["lr"].append(optimizer.param_groups[0]["lr"])

        state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
        if monitor_loss < best_loss:
            best_loss = monitor_loss
            best_model_path = os.path.join(checkpoint_dir, f"{args.arch}_best_model.pth")
            torch.save(state, best_model_path)
            print(f"New best model saved: {best_model_path}")

        if epoch % 10 == 0:
            checkpoint_path = os.path.join(checkpoint_dir, f"{args.arch}_epoch{epoch}.pth")
            torch.save(state, checkpoint_path)
            print(f"Checkpoint saved: {checkpoint_path}")

    final_model_path = os.path.join(checkpoint_dir, f"{args.arch}_final_model.pth")
    state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
    torch.save(state, final_model_path)
    print(f"Final model saved: {final_model_path}")

    # Save training history CSV
    csv_path = os.path.join(plots_dir, "training_history.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history.keys())
        writer.writeheader()
        for i in range(len(history["epoch"])):
            writer.writerow({k: history[k][i] for k in history})
    print(f"Training history CSV saved: {csv_path}")

    # plot training curves
    epochs = history["epoch"]

    # 1. Loss curve
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history["loss"], color="steelblue", lw=2, label="Train Loss")
    if val_loader is not None:
        ax.plot(epochs, history["val_loss"], color="tomato", lw=2, label="Val Loss")
        ax.legend()
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.set_title("Training & Validation Loss Over Epochs", fontweight="bold")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "loss_curve.png"), dpi=150)
    plt.close()

    # 2. F1 & IoU curves
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history["f1"],  color="darkorange", lw=2, label="F1")
    ax.plot(epochs, history["iou"], color="green",      lw=2, label="IoU")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Score")
    ax.set_title("F1 & IoU Over Epochs", fontweight="bold")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "f1_iou_curve.png"), dpi=150)
    plt.close()

    # 3. Precision & Recall curves
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history["precision"], color="purple",  lw=2, label="Precision")
    ax.plot(epochs, history["recall"],    color="crimson", lw=2, label="Recall")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Score")
    ax.set_title("Precision & Recall Over Epochs", fontweight="bold")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "precision_recall_curve.png"), dpi=150)
    plt.close()

    # 4. All metrics in one overview
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    metric_cfg = [
        ("loss",        "Loss",        "steelblue"),
        ("f1",          "F1",          "darkorange"),
        ("iou",         "IoU",         "green"),
        ("accuracy",    "Accuracy",    "teal"),
        ("precision",   "Precision",   "purple"),
        ("recall",      "Recall",      "crimson"),
    ]
    for ax, (key, label, color) in zip(axes.flat, metric_cfg):
        ax.plot(epochs, history[key], color=color, lw=2)
        ax.set_title(label, fontweight="bold")
        ax.set_xlabel("Epoch"); ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
    plt.suptitle("Training Metrics Overview", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "training_overview.png"), dpi=150)
    plt.close()

    print(f"Training plots saved to: {plots_dir}/")
    print("Training finished!")

if __name__ == "__main__":
    main()
