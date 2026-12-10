"""Role 5: Decoupled evaluation, comparison curves, confusion matrices, and medical error analysis."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from typing import Any

from PIL import Image

from src.config import (
    CLASS_TO_IDX,
    DRIVE_ARTIFACT_DIR,
    IDX_TO_CLASS,
    IMG_SIZE,
    NUM_CLASSES,
)
from src.dataset import denormalize

MODEL_ORDER: tuple[str, ...] = ("nn", "cnn", "transfer")
MODEL_DISPLAY_NAMES: dict[str, str] = {
    "nn": "NN (MLP Baseline)",
    "cnn": "Custom CNN (Scratch)",
    "transfer": "Transfer Learning (ResNet18)",
}
COMPARISON_CSV_COLUMNS: tuple[str, ...] = (
    "model_key",
    "model_label",
    "param_count",
    "train_time_sec",
    "test_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "min_tumor_recall",
    "binary_tumor_recall",
    "tumor_missed_as_notumor",
)


def load_predictions_csv(pred_csv_path: Path) -> list[dict[str, Any]]:
    """Load test predictions CSV persisted on Google Drive."""
    path = Path(pred_csv_path)
    rows: list[dict[str, Any]] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            probs = [float(row[f"prob_{i}"]) for i in range(NUM_CLASSES)]
            rows.append(
                {
                    "filepath": row["filepath"],
                    "y_true": int(row["y_true"]),
                    "y_pred": int(row["y_pred"]),
                    "probs": probs,
                    "confidence": max(probs),
                }
            )
    if not rows:
        raise ValueError(f"Prediction CSV is empty: {path}")
    return rows


def compute_classification_metrics(
    predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute confusion matrix, macro metrics, per-class metrics, and clinical tumor recall."""
    cm = [[0 for _ in range(NUM_CLASSES)] for _ in range(NUM_CLASSES)]
    for row in predictions:
        yt = int(row["y_true"])
        yp = int(row["y_pred"])
        cm[yt][yp] += 1

    total = len(predictions)
    correct = sum(cm[i][i] for i in range(NUM_CLASSES))
    accuracy = correct / total if total > 0 else 0.0

    notumor_idx = CLASS_TO_IDX["notumor"]
    per_class: dict[str, dict[str, Any]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    tumor_recalls: list[float] = []
    total_tumor_samples = 0
    total_tumor_detected = 0
    tumor_missed_as_notumor = 0

    for idx in range(NUM_CLASSES):
        label = IDX_TO_CLASS[idx]
        tp = cm[idx][idx]
        fp = sum(cm[r][idx] for r in range(NUM_CLASSES) if r != idx)
        fn = sum(cm[idx][c] for c in range(NUM_CLASSES) if c != idx)
        support = sum(cm[idx])

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            (2.0 * precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

        fn_as_notumor = cm[idx][notumor_idx] if idx != notumor_idx else 0
        if idx != notumor_idx:
            if support > 0:
                tumor_recalls.append(recall)
            total_tumor_samples += support
            tumor_missed_as_notumor += fn_as_notumor
            total_tumor_detected += support - fn_as_notumor

        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "false_negative_as_notumor": fn_as_notumor,
        }

    min_tumor_recall = min(tumor_recalls) if tumor_recalls else 0.0
    binary_tumor_recall = (
        total_tumor_detected / total_tumor_samples
        if total_tumor_samples > 0
        else 0.0
    )

    return {
        "confusion_matrix": cm,
        "test_accuracy": accuracy,
        "macro_precision": sum(precisions) / NUM_CLASSES,
        "macro_recall": sum(recalls) / NUM_CLASSES,
        "macro_f1": sum(f1s) / NUM_CLASSES,
        "min_tumor_recall": min_tumor_recall,
        "binary_tumor_recall": binary_tumor_recall,
        "tumor_missed_as_notumor": tumor_missed_as_notumor,
        "per_class": per_class,
        "total_samples": total,
    }


def plot_comparison_curves(
    histories: dict[str, dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot side-by-side Train/Val Accuracy and Loss curves across all models."""
    import matplotlib.pyplot as plt

    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(14, 5))
    colors = {"nn": "#1f77b4", "cnn": "#2ca02c", "transfer": "#d62728"}

    for key, hist in histories.items():
        label = MODEL_DISPLAY_NAMES.get(key, key)
        color = colors.get(key, None)
        epochs = list(range(1, len(hist["train_acc"]) + 1))

        ax_acc.plot(epochs, hist["train_acc"], linestyle="--", color=color, alpha=0.7, label=f"{label} Train")
        ax_acc.plot(epochs, hist["val_acc"], linestyle="-", marker="o", markersize=3, color=color, label=f"{label} Val")

        ax_loss.plot(epochs, hist["train_loss"], linestyle="--", color=color, alpha=0.7, label=f"{label} Train")
        ax_loss.plot(epochs, hist["val_loss"], linestyle="-", marker="o", markersize=3, color=color, label=f"{label} Val")

        if "stage_boundary_epoch" in hist and hist["stage_boundary_epoch"] > 0:
            boundary = hist["stage_boundary_epoch"] + 0.5
            ax_acc.axvline(boundary, color=color, linestyle=":", alpha=0.8)
            ax_loss.axvline(boundary, color=color, linestyle=":", alpha=0.8)

    ax_acc.set_title("Training & Validation Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_ylim(0.0, 1.05)
    ax_acc.grid(True, linestyle="--", alpha=0.35)
    ax_acc.legend(fontsize=8)

    ax_loss.set_title("Training & Validation Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.grid(True, linestyle="--", alpha=0.35)
    ax_loss.legend(fontsize=8)

    fig.suptitle("Model Comparison Learning Curves (NN vs. Custom CNN vs. ResNet18)", fontsize=13)
    fig.tight_layout()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    return out_file


def plot_confusion_matrix(
    cm: list[list[int]],
    model_key: str,
    output_path: Path,
) -> Path:
    """Render raw and row-normalized 4x4 confusion matrices for a model."""
    import matplotlib.pyplot as plt

    labels = [IDX_TO_CLASS[i] for i in range(NUM_CLASSES)]
    row_totals = [sum(row) for row in cm]
    cm_norm = [
        [
            (cm[r][c] / row_totals[r]) if row_totals[r] > 0 else 0.0
            for c in range(NUM_CLASSES)
        ]
        for r in range(NUM_CLASSES)
    ]

    fig, (ax_raw, ax_norm) = plt.subplots(1, 2, figsize=(12, 5))
    for ax, matrix, title, fmt in (
        (ax_raw, cm, "Raw Counts", "d"),
        (ax_norm, cm_norm, "Normalized (Recall)", ".2%"),
    ):
        im = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(range(NUM_CLASSES))
        ax.set_yticks(range(NUM_CLASSES))
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(title)

        max_val = max(max(row) for row in matrix) or 1.0
        thresh = max_val / 2.0
        for r in range(NUM_CLASSES):
            for c in range(NUM_CLASSES):
                val = matrix[r][c]
                text_str = f"{val:d}" if fmt == "d" else f"{val:.1%}"
                ax.text(
                    c,
                    r,
                    text_str,
                    ha="center",
                    va="center",
                    color="white" if val > thresh else "black",
                    fontsize=9,
                )

    model_label = MODEL_DISPLAY_NAMES.get(model_key, model_key)
    fig.suptitle(f"Confusion Matrix — {model_label}", fontsize=13)
    fig.tight_layout()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    return out_file


def _load_display_image(
    img_path: Path,
    eval_transform: Any | None = None,
) -> Any:
    """Load an RGB scan and pass through eval_transform + denormalize when available."""
    with Image.open(img_path) as img:
        rgb_img = img.convert("RGB")
        if eval_transform is not None:
            tensor = eval_transform(rgb_img)
            denorm = denormalize(tensor)
            return denorm.permute(1, 2, 0).cpu().numpy()
        return rgb_img.resize((IMG_SIZE, IMG_SIZE))


def plot_error_analysis(
    predictions: list[dict[str, Any]],
    model_key: str,
    dataset_root: Path | None,
    output_path: Path,
    max_samples: int = 8,
) -> Path:
    """Plot a grid of misclassified MRIs prioritizing dangerous tumor->notumor false negatives."""
    import matplotlib.pyplot as plt

    notumor_idx = CLASS_TO_IDX["notumor"]
    errors = [row for row in predictions if row["y_true"] != row["y_pred"]]

    # Prioritize clinical false negatives (tumor misclassified as notumor), then high confidence errors
    errors.sort(
        key=lambda r: (
            0 if (r["y_true"] != notumor_idx and r["y_pred"] == notumor_idx) else 1,
            -float(r["confidence"]),
        )
    )
    selected = errors[:max_samples]
    model_label = MODEL_DISPLAY_NAMES.get(model_key, model_key)

    if not selected:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            f"{model_label}\n0 misclassifications on evaluated test samples.",
            ha="center",
            va="center",
            fontsize=11,
        )
        fig.tight_layout()
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_file, dpi=150)
        plt.close(fig)
        return out_file

    eval_tf = None
    if importlib.util.find_spec("torchvision") is not None:
        from src.dataset import get_transforms

        _, eval_tf = get_transforms(img_size=IMG_SIZE)

    cols = min(4, len(selected))
    rows = (len(selected) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 3.8))
    if rows == 1 and cols == 1:
        axes_flat = [axes]
    elif rows == 1 or cols == 1:
        axes_flat = list(axes)
    else:
        axes_flat = [ax for row_axes in axes for ax in row_axes]

    root = Path(dataset_root) if dataset_root is not None else None
    for idx, ax in enumerate(axes_flat):
        ax.axis("off")
        if idx >= len(selected):
            continue
        item = selected[idx]
        true_lbl = IDX_TO_CLASS[item["y_true"]]
        pred_lbl = IDX_TO_CLASS[item["y_pred"]]
        conf_pct = item["confidence"] * 100.0
        is_clinical_fn = item["y_true"] != notumor_idx and item["y_pred"] == notumor_idx

        img_loaded = False
        if root is not None:
            candidate = root / item["filepath"]
            if candidate.exists():
                ax.imshow(_load_display_image(candidate, eval_transform=eval_tf))
                img_loaded = True
        if not img_loaded:
            ax.text(
                0.5,
                0.5,
                f"Image unavailable locally:\n{Path(item['filepath']).name}",
                ha="center",
                va="center",
                fontsize=8,
            )

        prefix = "[CLINICAL FN] " if is_clinical_fn else ""
        title_color = "crimson" if is_clinical_fn else "black"
        ax.set_title(
            f"{prefix}True: {true_lbl}\nPred: {pred_lbl} ({conf_pct:.1f}%)",
            fontsize=9,
            color=title_color,
        )

    fig.suptitle(
        f"Error Analysis — {model_label} (Clinical False Negatives Highlighted)",
        fontsize=12,
    )
    fig.tight_layout()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    return out_file


def format_markdown_comparison_table(rows: list[dict[str, Any]]) -> str:
    """Format model comparison rows as a Markdown table matching README.md."""
    header = (
        "| Model | Parameters | Training Time | Test Accuracy | "
        "Macro Precision | Macro Recall | Macro F1 | Min Tumor Recall (vs. `notumor` FN) |\n"
        "|---|---|---|---|---|---|---|---|"
    )
    lines = [header]
    for row in rows:
        lines.append(
            f"| **{row['model_label']}** | "
            f"{int(row['param_count']):,} | "
            f"{float(row['train_time_sec']):.1f}s | "
            f"{float(row['test_accuracy']):.2%} | "
            f"{float(row['macro_precision']):.2%} | "
            f"{float(row['macro_recall']):.2%} | "
            f"{float(row['macro_f1']):.2%} | "
            f"{float(row['min_tumor_recall']):.2%} ({int(row['tumor_missed_as_notumor'])} FN) |"
        )
    return "\n".join(lines)


def evaluate_models(
    artifact_dir: Path = DRIVE_ARTIFACT_DIR,
    dataset_root: Path | None = None,
    model_keys: tuple[str, ...] = MODEL_ORDER,
    render_plots: bool = True,
) -> dict[str, Any]:
    """Load Drive histories/predictions, compute metrics, save comparison CSV, and render figures."""
    art_dir = Path(artifact_dir)
    art_dir.mkdir(parents=True, exist_ok=True)

    histories: dict[str, dict[str, Any]] = {}
    predictions_map: dict[str, list[dict[str, Any]]] = {}
    details: dict[str, dict[str, Any]] = {}
    comparison_rows: list[dict[str, Any]] = []
    generated_files: list[Path] = []

    for key in model_keys:
        hist_path = art_dir / f"history_{key}.json"
        pred_path = art_dir / f"test_preds_{key}.csv"
        if not hist_path.exists() or not pred_path.exists():
            continue

        with hist_path.open("r", encoding="utf-8") as f:
            hist = json.load(f)
        preds = load_predictions_csv(pred_path)
        metrics = compute_classification_metrics(preds)

        histories[key] = hist
        predictions_map[key] = preds
        details[key] = {"history": hist, "metrics": metrics}

        comparison_rows.append(
            {
                "model_key": key,
                "model_label": MODEL_DISPLAY_NAMES.get(key, key),
                "param_count": int(hist["param_count"]),
                "train_time_sec": round(float(hist["train_time_sec"]), 3),
                "test_accuracy": round(metrics["test_accuracy"], 6),
                "macro_precision": round(metrics["macro_precision"], 6),
                "macro_recall": round(metrics["macro_recall"], 6),
                "macro_f1": round(metrics["macro_f1"], 6),
                "min_tumor_recall": round(metrics["min_tumor_recall"], 6),
                "binary_tumor_recall": round(metrics["binary_tumor_recall"], 6),
                "tumor_missed_as_notumor": int(metrics["tumor_missed_as_notumor"]),
            }
        )

    if not comparison_rows:
        raise FileNotFoundError(
            f"No model artifacts (history_<model>.json + test_preds_<model>.csv) found in {art_dir}"
        )

    comp_csv = art_dir / "model_comparison.csv"
    with comp_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(COMPARISON_CSV_COLUMNS))
        writer.writeheader()
        writer.writerows(comparison_rows)
    generated_files.append(comp_csv)

    if render_plots:
        curves_path = plot_comparison_curves(
            histories, art_dir / "comparison_curves.png"
        )
        generated_files.append(curves_path)
        for key in histories:
            cm_path = plot_confusion_matrix(
                details[key]["metrics"]["confusion_matrix"],
                model_key=key,
                output_path=art_dir / f"confusion_matrix_{key}.png",
            )
            err_path = plot_error_analysis(
                predictions_map[key],
                model_key=key,
                dataset_root=dataset_root,
                output_path=art_dir / f"error_analysis_{key}.png",
            )
            generated_files.extend([cm_path, err_path])

    best_row = max(
        comparison_rows,
        key=lambda r: (r["macro_f1"], r["min_tumor_recall"], r["test_accuracy"]),
    )

    return {
        "comparison_rows": comparison_rows,
        "comparison_csv": comp_csv,
        "markdown_table": format_markdown_comparison_table(comparison_rows),
        "details": details,
        "best_model": best_row,
        "generated_files": generated_files,
    }
