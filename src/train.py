"""Unified AMP training engine with Drive persistence, idempotency, and VRAM cleanup."""

from __future__ import annotations

import csv
import gc
import importlib.util
import json
import time
from pathlib import Path
from typing import Any

from src.config import (
    DEFAULT_EPOCHS,
    DRIVE_ARTIFACT_DIR,
    EARLY_STOPPING_PATIENCE,
    FORCE_RETRAIN,
    LR_SCHEDULER_PATIENCE,
    NUM_CLASSES,
    SEED,
    SMOKE_TEST,
    SMOKE_TEST_EPOCHS,
    SMOKE_TEST_MAX_BATCHES,
    TRANSFER_STAGE1_EPOCHS,
    TRANSFER_STAGE1_LR,
    TRANSFER_STAGE2_EPOCHS,
    TRANSFER_STAGE2_LR,
    WEIGHT_DECAY,
    assert_colab_runtime,
    set_seed,
)

PRED_CSV_COLUMNS: tuple[str, ...] = (
    "filepath",
    "y_true",
    "y_pred",
    "prob_0",
    "prob_1",
    "prob_2",
    "prob_3",
)
HISTORY_REQUIRED_KEYS: tuple[str, ...] = (
    "model_name",
    "train_loss",
    "val_loss",
    "train_acc",
    "val_acc",
    "param_count",
    "train_time_sec",
)


def get_artifact_paths(
    model_name: str, artifact_dir: Path = DRIVE_ARTIFACT_DIR
) -> dict[str, Path]:
    """Return canonical checkpoint, history JSON, and prediction CSV paths."""
    base = Path(artifact_dir)
    return {
        "checkpoint": base / f"best_{model_name}.pth",
        "history": base / f"history_{model_name}.json",
        "predictions": base / f"test_preds_{model_name}.csv",
    }


def artifacts_exist(
    model_name: str, artifact_dir: Path = DRIVE_ARTIFACT_DIR
) -> bool:
    """Return True if all training/prediction artifacts for a model exist and are non-empty."""
    paths = get_artifact_paths(model_name, artifact_dir=artifact_dir)
    return all(p.exists() and p.stat().st_size > 0 for p in paths.values())


def load_history(model_name: str, artifact_dir: Path = DRIVE_ARTIFACT_DIR) -> dict[str, Any]:
    """Load persisted training history JSON for a model."""
    history_path = get_artifact_paths(model_name, artifact_dir=artifact_dir)["history"]
    with history_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def release_vram() -> None:
    """Trigger Python GC and release unused CUDA cached memory on T4 GPU."""
    gc.collect()
    if importlib.util.find_spec("torch") is not None:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class EarlyStopping:
    """Track validation loss improvements and signal early stopping."""

    def __init__(
        self, patience: int = EARLY_STOPPING_PATIENCE, min_delta: float = 0.0
    ) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss: float = float("inf")
        self.counter: int = 0
        self.should_stop: bool = False

    def step(self, val_loss: float) -> bool:
        """Update state with current val_loss; return True if a new best was achieved."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False


def _run_epoch(
    model: Any,
    loader: Any,
    criterion: Any,
    device: Any,
    optimizer: Any | None = None,
    scaler: Any | None = None,
    max_batches: int | None = None,
) -> tuple[float, float]:
    """Run one training or validation epoch with AMP autocast."""
    import torch

    is_train = optimizer is not None
    model.train(mode=is_train)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    use_amp = device.type == "cuda"

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch_idx, (images, targets) in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            images = images.to(device, non_blocking=use_amp)
            targets = targets.to(device, non_blocking=use_amp)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            if is_train:
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            batch_size = targets.size(0)
            total_loss += float(loss.detach().item()) * batch_size
            preds = logits.detach().argmax(dim=-1)
            total_correct += int((preds == targets).sum().item())
            total_samples += batch_size

    if total_samples == 0:
        raise ValueError("DataLoader yielded zero samples during epoch execution.")

    return total_loss / total_samples, total_correct / total_samples


def _extract_loader_filepaths(loader: Any, count: int) -> list[str]:
    """Extract ordered filepaths from a dataset if available, else generate placeholders."""
    dataset = getattr(loader, "dataset", None)
    records = getattr(dataset, "records", None)
    if isinstance(records, list) and len(records) >= count:
        return [str(records[i]["filepath"]) for i in range(count)]
    return [f"sample_{i}" for i in range(count)]


def predict_and_save(
    model: Any,
    test_loader: Any,
    device: Any,
    output_csv: Path,
    max_batches: int | None = None,
) -> Path:
    """Evaluate model on test_loader and save probability predictions CSV."""
    import torch

    model.eval()
    use_amp = device.type == "cuda"

    y_true: list[int] = []
    y_pred: list[int] = []
    probs_list: list[list[float]] = []

    with torch.no_grad():
        for batch_idx, (images, targets) in enumerate(test_loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            images = images.to(device, non_blocking=use_amp)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                probs = torch.softmax(logits.float(), dim=-1)

            preds = probs.argmax(dim=-1)
            y_true.extend(int(t) for t in targets.tolist())
            y_pred.extend(int(p) for p in preds.cpu().tolist())
            probs_list.extend(probs.cpu().tolist())

    filepaths = _extract_loader_filepaths(test_loader, len(y_true))
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(PRED_CSV_COLUMNS))
        writer.writeheader()
        for fp, yt, yp, prob_vec in zip(filepaths, y_true, y_pred, probs_list):
            if len(prob_vec) != NUM_CLASSES:
                raise ValueError(
                    f"Expected {NUM_CLASSES} class probabilities, got {len(prob_vec)}"
                )
            writer.writerow(
                {
                    "filepath": fp,
                    "y_true": yt,
                    "y_pred": yp,
                    "prob_0": round(float(prob_vec[0]), 6),
                    "prob_1": round(float(prob_vec[1]), 6),
                    "prob_2": round(float(prob_vec[2]), 6),
                    "prob_3": round(float(prob_vec[3]), 6),
                }
            )
    return out_path


def _save_history_json(history: dict[str, Any], history_path: Path) -> Path:
    """Persist training history metrics atomically as JSON."""
    out_path = Path(history_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    return out_path


def _run_training_loop(
    model: Any,
    train_loader: Any,
    val_loader: Any,
    lr: float,
    epochs: int,
    checkpoint_path: Path,
    device: Any,
    early_stopping: EarlyStopping,
    max_batches: int | None = None,
) -> dict[str, list[float]]:
    """Run multi-epoch AMP training with AdamW, ReduceLROnPlateau, and checkpointing."""
    import torch
    import torch.nn as nn

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=lr, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=LR_SCHEDULER_PATIENCE
    )
    criterion = nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    metrics: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    for _epoch in range(epochs):
        train_loss, train_acc = _run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            scaler=scaler,
            max_batches=max_batches,
        )
        val_loss, val_acc = _run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            optimizer=None,
            scaler=None,
            max_batches=max_batches,
        )

        scheduler.step(val_loss)
        metrics["train_loss"].append(round(train_loss, 6))
        metrics["val_loss"].append(round(val_loss, 6))
        metrics["train_acc"].append(round(train_acc, 6))
        metrics["val_acc"].append(round(val_acc, 6))

        if early_stopping.step(val_loss):
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), checkpoint_path)

        if early_stopping.should_stop:
            break

    del optimizer, scheduler, scaler
    release_vram()
    return metrics


def train_model(
    model_name: str,
    model_fn: Any,
    train_loader: Any,
    val_loader: Any,
    test_loader: Any,
    lr: float,
    epochs: int = DEFAULT_EPOCHS,
    artifact_dir: Path = DRIVE_ARTIFACT_DIR,
    smoke_test: bool = SMOKE_TEST,
    force_retrain: bool = FORCE_RETRAIN,
    seed: int = SEED,
) -> dict[str, Any]:
    """Train a single-stage model (NN or CNN) with AMP, Drive persistence, and idempotency."""
    if not smoke_test:
        assert_colab_runtime()

    set_seed(seed)
    paths = get_artifact_paths(model_name, artifact_dir=artifact_dir)
    Path(artifact_dir).mkdir(parents=True, exist_ok=True)

    if artifacts_exist(model_name, artifact_dir=artifact_dir) and not force_retrain:
        return load_history(model_name, artifact_dir=artifact_dir)

    import torch
    from src.models import count_parameters

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_fn().to(device)
    param_count = count_parameters(model)

    effective_epochs = SMOKE_TEST_EPOCHS if smoke_test else epochs
    max_batches = SMOKE_TEST_MAX_BATCHES if smoke_test else None
    early_stopping = EarlyStopping(patience=EARLY_STOPPING_PATIENCE)

    start_time = time.perf_counter()
    metrics = _run_training_loop(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=lr,
        epochs=effective_epochs,
        checkpoint_path=paths["checkpoint"],
        device=device,
        early_stopping=early_stopping,
        max_batches=max_batches,
    )
    train_time_sec = round(time.perf_counter() - start_time, 3)

    if paths["checkpoint"].exists():
        state_dict = torch.load(
            paths["checkpoint"], map_location=device, weights_only=True
        )
        model.load_state_dict(state_dict)

    predict_and_save(
        model=model,
        test_loader=test_loader,
        device=device,
        output_csv=paths["predictions"],
        max_batches=max_batches,
    )

    history = {
        "model_name": model_name,
        "train_loss": metrics["train_loss"],
        "val_loss": metrics["val_loss"],
        "train_acc": metrics["train_acc"],
        "val_acc": metrics["val_acc"],
        "param_count": param_count,
        "train_time_sec": train_time_sec,
        "epochs_ran": len(metrics["train_loss"]),
        "best_val_loss": round(float(early_stopping.best_loss), 6),
        "smoke_test": bool(smoke_test),
    }
    _save_history_json(history, paths["history"])

    del model
    release_vram()
    return history


def train_transfer_two_stage(
    model_fn: Any,
    train_loader: Any,
    val_loader: Any,
    test_loader: Any,
    model_name: str = "transfer",
    stage1_lr: float = TRANSFER_STAGE1_LR,
    stage2_lr: float = TRANSFER_STAGE2_LR,
    stage1_epochs: int = TRANSFER_STAGE1_EPOCHS,
    stage2_epochs: int = TRANSFER_STAGE2_EPOCHS,
    artifact_dir: Path = DRIVE_ARTIFACT_DIR,
    smoke_test: bool = SMOKE_TEST,
    force_retrain: bool = FORCE_RETRAIN,
    seed: int = SEED,
) -> dict[str, Any]:
    """Train ResNet18 in two stages: frozen backbone head warmup then layer4 fine-tuning."""
    if not smoke_test:
        assert_colab_runtime()

    set_seed(seed)
    paths = get_artifact_paths(model_name, artifact_dir=artifact_dir)
    Path(artifact_dir).mkdir(parents=True, exist_ok=True)

    if artifacts_exist(model_name, artifact_dir=artifact_dir) and not force_retrain:
        return load_history(model_name, artifact_dir=artifact_dir)

    import torch
    from src.models import count_parameters

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_fn().to(device)
    param_count = count_parameters(model)

    eff_stage1_epochs = SMOKE_TEST_EPOCHS if smoke_test else stage1_epochs
    eff_stage2_epochs = SMOKE_TEST_EPOCHS if smoke_test else stage2_epochs
    max_batches = SMOKE_TEST_MAX_BATCHES if smoke_test else None

    early_stopping = EarlyStopping(patience=EARLY_STOPPING_PATIENCE)
    start_time = time.perf_counter()

    # Stage 1: Feature extraction (freeze backbone, train fc only)
    model.freeze_backbone()
    s1_metrics = _run_training_loop(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=stage1_lr,
        epochs=eff_stage1_epochs,
        checkpoint_path=paths["checkpoint"],
        device=device,
        early_stopping=early_stopping,
        max_batches=max_batches,
    )

    if paths["checkpoint"].exists():
        model.load_state_dict(
            torch.load(paths["checkpoint"], map_location=device, weights_only=True)
        )

    # Stage 2: Fine-tuning (unfreeze layer4 + fc, lower LR, reset patience while keeping best_loss)
    model.unfreeze_for_finetuning()
    early_stopping.counter = 0
    early_stopping.should_stop = False
    s2_metrics = _run_training_loop(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=stage2_lr,
        epochs=eff_stage2_epochs,
        checkpoint_path=paths["checkpoint"],
        device=device,
        early_stopping=early_stopping,
        max_batches=max_batches,
    )

    train_time_sec = round(time.perf_counter() - start_time, 3)

    if paths["checkpoint"].exists():
        model.load_state_dict(
            torch.load(paths["checkpoint"], map_location=device, weights_only=True)
        )

    predict_and_save(
        model=model,
        test_loader=test_loader,
        device=device,
        output_csv=paths["predictions"],
        max_batches=max_batches,
    )

    history = {
        "model_name": model_name,
        "train_loss": s1_metrics["train_loss"] + s2_metrics["train_loss"],
        "val_loss": s1_metrics["val_loss"] + s2_metrics["val_loss"],
        "train_acc": s1_metrics["train_acc"] + s2_metrics["train_acc"],
        "val_acc": s1_metrics["val_acc"] + s2_metrics["val_acc"],
        "stage_boundary_epoch": len(s1_metrics["train_loss"]),
        "param_count": param_count,
        "train_time_sec": train_time_sec,
        "epochs_ran": len(s1_metrics["train_loss"]) + len(s2_metrics["train_loss"]),
        "best_val_loss": round(float(early_stopping.best_loss), 6),
        "smoke_test": bool(smoke_test),
    }
    _save_history_json(history, paths["history"])

    del model
    release_vram()
    return history
