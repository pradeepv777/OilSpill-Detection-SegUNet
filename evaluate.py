import os
import csv
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from torch.utils.data import DataLoader, ConcatDataset
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    roc_curve, auc,
    precision_recall_curve, average_precision_score,
)
from dataset import OilSpillDataset
from model import MODELS, get_device
import argparse


def plot_confusion_matrix(cm, save_path):
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Background", "Oil Spill"])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, colorbar=True, cmap="Blues", values_format="d")
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Confusion matrix saved → {save_path}")


def plot_roc_curve(fpr, tpr, roc_auc, save_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="steelblue", lw=2, label=f"ROC (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  ROC curve saved        → {save_path}")


def plot_pr_curve(precision, recall, ap, save_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, color="darkorange", lw=2, label=f"PR (AP = {ap:.4f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve", fontsize=14, fontweight="bold")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  PR curve saved         → {save_path}")


def save_metrics_csv(metrics, save_path):
    with open(save_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=metrics.keys())
        writer.writeheader()
        writer.writerow(metrics)
    print(f"  Metrics CSV saved      → {save_path}")


def evaluate(checkpoint_path, sensor, output_dir, batch_size, arch="segnet"):
    device = get_device()
    print(f"\nUsing device: {device}")

    model = MODELS[arch](in_channels=1, num_classes=1).to(device)
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()
    print(f"Model loaded from {checkpoint_path}\n")

    sensors = ["palsar", "sentinel"] if sensor == "both" else [sensor]
    datasets = [OilSpillDataset(split="test", sensor=s) for s in sensors]
    test_dataset = ConcatDataset(datasets) if len(datasets) > 1 else datasets[0]
    loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    tp = fp = fn = tn = 0
    sub_probs = []
    sub_labels = []
    subsample_step = 10  # shortcut: 10x subsample keeps ROC/PR in RAM; use histogram bins for huge sets

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            probs = torch.sigmoid(model(images)).cpu().numpy().reshape(-1)
            labels = (masks.numpy().reshape(-1) > 0.5).astype(np.uint8)
            preds = (probs > 0.5).astype(np.uint8)

            tp += int(((preds == 1) & (labels == 1)).sum())
            fp += int(((preds == 1) & (labels == 0)).sum())
            fn += int(((preds == 0) & (labels == 1)).sum())
            tn += int(((preds == 0) & (labels == 0)).sum())

            sub_probs.append(probs[::subsample_step])
            sub_labels.append(labels[::subsample_step])

    sub_probs = np.concatenate(sub_probs)
    sub_labels = np.concatenate(sub_labels)

    smooth = 1e-7
    accuracy    = (tp + tn) / (tp + tn + fp + fn + smooth)
    precision   = tp / (tp + fp + smooth)
    recall      = tp / (tp + fn + smooth)
    specificity = tn / (tn + fp + smooth)
    f1          = 2 * precision * recall / (precision + recall + smooth)
    iou         = tp / (tp + fp + fn + smooth)
    dice        = 2 * tp / (2 * tp + fp + fn + smooth)

    metrics = {
        "accuracy": round(accuracy, 6), "precision": round(precision, 6),
        "recall": round(recall, 6), "specificity": round(specificity, 6),
        "f1": round(f1, 6), "iou": round(iou, 6), "dice": round(dice, 6),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }

    print("─" * 45)
    for k, v in metrics.items():
        print(f"  {k:12s}: {v}")
    print("─" * 45)

    fpr, tpr, _            = roc_curve(sub_labels, sub_probs)
    roc_auc                = auc(fpr, tpr)
    prec_c, rec_c, _       = precision_recall_curve(sub_labels, sub_probs)
    ap                     = average_precision_score(sub_labels, sub_probs)
    cm                     = np.array([[tn, fp], [fn, tp]])
    metrics["roc_auc"]     = round(float(roc_auc), 6)
    metrics["avg_precision"] = round(float(ap), 6)

    os.makedirs(output_dir, exist_ok=True)
    print("Saving evaluation outputs:")
    plot_confusion_matrix(cm, os.path.join(output_dir, "confusion_matrix.png"))
    plot_roc_curve(fpr, tpr, roc_auc, os.path.join(output_dir, "roc_curve.png"))
    plot_pr_curve(prec_c, rec_c, ap, os.path.join(output_dir, "pr_curve.png"))
    save_metrics_csv(metrics, os.path.join(output_dir, "metrics_summary.csv"))
    print("\nEvaluation complete.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="models/saved_models/segnet_best_model.pth")
    parser.add_argument("--sensor", type=str, choices=["palsar", "sentinel", "both"], default="both")
    parser.add_argument("--output", type=str, default="evaluation/segnet")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--arch", type=str, choices=list(MODELS), default="segnet")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.sensor, args.output, args.batch_size, args.arch)

if __name__ == "__main__":
    main()
