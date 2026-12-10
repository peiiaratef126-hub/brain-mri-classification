"""Role 1: Dataset download (Colab-only), cleaning, EDA, relative-path splitting, and DataLoaders."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

from src.config import (
    BATCH_SIZE,
    CLASS_TO_IDX,
    DRIVE_ARTIFACT_DIR,
    IDX_TO_CLASS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    KAGGLE_DATASET_HANDLE,
    NUM_CLASSES,
    NUM_WORKERS,
    SEED,
    VAL_RATIO,
    assert_colab_runtime,
)

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
)
SPLITS_CSV_COLUMNS: tuple[str, ...] = ("filepath", "label", "class_idx", "split")


def download_dataset(dataset_handle: str = KAGGLE_DATASET_HANDLE) -> Path:
    """Download the Brain MRI dataset server-to-server inside Google Colab only."""
    assert_colab_runtime()
    import kagglehub

    downloaded_path = kagglehub.dataset_download(dataset_handle)
    return Path(downloaded_path)


def find_dataset_dirs(dataset_root: Path) -> tuple[Path, Path]:
    """Locate Training and Testing directories dynamically via case-insensitive rglob."""
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    candidates: dict[str, list[Path]] = {"training": [], "testing": []}
    for path in root.rglob("*"):
        if path.is_dir():
            lower_name = path.name.lower()
            if lower_name in candidates:
                candidates[lower_name].append(path)

    def _pick_best(dirs: list[Path], label: str) -> Path:
        if not dirs:
            raise FileNotFoundError(
                f"Could not find '{label}' directory under dataset root: {root}"
            )
        # Prefer directory that contains known class subdirectories, shallowest first.
        def _score(d: Path) -> tuple[int, int]:
            subdirs = {p.name.lower() for p in d.iterdir() if p.is_dir()}
            has_classes = int(bool(subdirs & set(CLASS_TO_IDX.keys())))
            return (-has_classes, len(d.parts))

        return sorted(dirs, key=_score)[0]

    training_dir = _pick_best(candidates["training"], "Training")
    testing_dir = _pick_best(candidates["testing"], "Testing")
    return training_dir, testing_dir


def _compute_sha256(path: Path) -> str:
    """Compute SHA-256 byte hash for exact duplicate detection."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _compute_ahash(img: Image.Image, hash_size: int = 8) -> str:
    """Compute an 8x8 perceptual average hash (aHash) from a PIL image."""
    gray = img.convert("L").resize((hash_size, hash_size), Image.Resampling.BILINEAR)
    pixels = list(
        gray.get_flattened_data()
        if hasattr(gray, "get_flattened_data")
        else gray.getdata()
    )
    mean_val = sum(pixels) / len(pixels)
    bits = "".join("1" if px >= mean_val else "0" for px in pixels)
    return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"


def _scan_split_dir(
    split_dir: Path,
    dataset_root: Path,
    source_split: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Verify images in a Training/Testing directory and extract metadata."""
    valid_records: list[dict[str, Any]] = []
    corrupted_files: list[str] = []

    for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        label = class_dir.name.lower()
        if label not in CLASS_TO_IDX:
            continue
        class_idx = CLASS_TO_IDX[label]

        for img_path in sorted(class_dir.rglob("*")):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            rel_path = img_path.relative_to(dataset_root).as_posix()
            try:
                with Image.open(img_path) as img:
                    img.verify()
                with Image.open(img_path) as img:
                    rgb_img = img.convert("RGB")
                    width, height = rgb_img.size
                    ahash = _compute_ahash(rgb_img)
                byte_hash = _compute_sha256(img_path)
            except Exception:
                corrupted_files.append(rel_path)
                continue

            valid_records.append(
                {
                    "filepath": rel_path,
                    "label": label,
                    "class_idx": class_idx,
                    "source_split": source_split,
                    "width": width,
                    "height": height,
                    "byte_hash": byte_hash,
                    "perceptual_hash": ahash,
                }
            )

    return valid_records, corrupted_files


def inspect_and_clean_dataset(dataset_root: Path) -> dict[str, Any]:
    """Verify readability, flag corrupted scans, and compute duplicate/EDA statistics."""
    root = Path(dataset_root)
    training_dir, testing_dir = find_dataset_dirs(root)

    train_records, train_corrupted = _scan_split_dir(training_dir, root, "training")
    test_records, test_corrupted = _scan_split_dir(testing_dir, root, "testing")

    all_records = train_records + test_records
    corrupted_files = train_corrupted + test_corrupted

    byte_counts = Counter(r["byte_hash"] for r in all_records)
    ahash_counts = Counter(r["perceptual_hash"] for r in all_records)

    byte_duplicates = sum(count - 1 for count in byte_counts.values() if count > 1)
    perceptual_duplicates = sum(
        count - 1 for count in ahash_counts.values() if count > 1
    )

    train_byte_hashes = {r["byte_hash"] for r in train_records}
    test_byte_hashes = {r["byte_hash"] for r in test_records}
    cross_split_exact_overlap = len(train_byte_hashes & test_byte_hashes)

    class_counts = {
        "training": dict(Counter(r["label"] for r in train_records)),
        "testing": dict(Counter(r["label"] for r in test_records)),
    }

    return {
        "dataset_root": str(root),
        "training_dir": str(training_dir),
        "testing_dir": str(testing_dir),
        "total_valid": len(all_records),
        "corrupted_count": len(corrupted_files),
        "corrupted_files": corrupted_files,
        "byte_duplicate_count": byte_duplicates,
        "perceptual_duplicate_count": perceptual_duplicates,
        "cross_split_exact_overlap": cross_split_exact_overlap,
        "class_counts": class_counts,
        "train_records": train_records,
        "test_records": test_records,
    }


def save_eda_plots(
    inspection: dict[str, Any],
    dataset_root: Path,
    artifact_dir: Path = DRIVE_ARTIFACT_DIR,
    samples_per_class: int = 3,
) -> tuple[Path, Path]:
    """Generate and persist EDA class distribution and RGB sample grids to Drive."""
    import matplotlib.pyplot as plt

    out_dir = Path(artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(dataset_root)

    classes = [IDX_TO_CLASS[i] for i in range(NUM_CLASSES)]
    train_counts = [inspection["class_counts"]["training"].get(c, 0) for c in classes]
    test_counts = [inspection["class_counts"]["testing"].get(c, 0) for c in classes]

    x_positions = list(range(len(classes)))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar([x - width / 2 for x in x_positions], train_counts, width, label="Training")
    ax.bar([x + width / 2 for x in x_positions], test_counts, width, label="Testing")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(classes)
    ax.set_ylabel("Image Count")
    ax.set_title("Brain MRI Class Distribution (Training vs. Testing)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    dist_path = out_dir / "eda_class_distribution.png"
    fig.savefig(dist_path, dpi=150)
    plt.close(fig)

    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in inspection["train_records"]:
        by_class[rec["label"]].append(rec)

    fig, axes = plt.subplots(
        NUM_CLASSES,
        samples_per_class,
        figsize=(samples_per_class * 3.2, NUM_CLASSES * 3.2),
    )
    for row_idx, label in enumerate(classes):
        samples = by_class[label][:samples_per_class]
        for col_idx in range(samples_per_class):
            ax = axes[row_idx][col_idx] if samples_per_class > 1 else axes[row_idx]
            ax.axis("off")
            if col_idx < len(samples):
                rec = samples[col_idx]
                with Image.open(root / rec["filepath"]) as img:
                    rgb = img.convert("RGB")
                    ax.imshow(rgb)
                ax.set_title(
                    f"{label}\n{rec['width']}x{rec['height']}", fontsize=9
                )

    fig.suptitle("Sample Brain MRI Scans by Class (RGB)", fontsize=13)
    fig.tight_layout()
    sample_path = out_dir / "eda_sample_grid.png"
    fig.savefig(sample_path, dpi=150)
    plt.close(fig)

    return dist_path, sample_path


def _stratified_split_indices(
    labels: list[int],
    val_ratio: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Compute stratified train/val indices using sklearn when available."""
    if importlib.util.find_spec("sklearn") is not None:
        from sklearn.model_selection import StratifiedShuffleSplit

        splitter = StratifiedShuffleSplit(
            n_splits=1, test_size=val_ratio, random_state=seed
        )
        dummy_x = list(range(len(labels)))
        train_idx, val_idx = next(splitter.split(dummy_x, labels))
        return list(train_idx), list(val_idx)

    # Pure-Python deterministic stratified fallback for lightweight local environments
    rng = random.Random(seed)
    by_label: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(labels):
        by_label[label].append(idx)

    train_indices: list[int] = []
    val_indices: list[int] = []
    for label in sorted(by_label):
        indices = list(by_label[label])
        rng.shuffle(indices)
        n_val = max(1, round(len(indices) * val_ratio)) if len(indices) > 1 else 0
        val_indices.extend(indices[:n_val])
        train_indices.extend(indices[n_val:])

    return sorted(train_indices), sorted(val_indices)


def _validate_relative_path(filepath: str) -> str:
    """Ensure split records never persist absolute filesystem paths."""
    normalized = Path(filepath).as_posix()
    if Path(normalized).is_absolute():
        raise ValueError(
            f"splits.csv must store relative paths only, got absolute path: {filepath}"
        )
    return normalized


def create_or_load_splits(
    dataset_root: Path,
    artifact_dir: Path = DRIVE_ARTIFACT_DIR,
    val_ratio: float = VAL_RATIO,
    seed: int = SEED,
    force_recreate: bool = False,
    inspection: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Create or load stratified 80/20 train/val + isolated test splits with relative paths."""
    out_dir = Path(artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits_path = out_dir / "splits.csv"

    if splits_path.exists() and not force_recreate:
        return load_splits(splits_path)

    if inspection is None:
        inspection = inspect_and_clean_dataset(dataset_root)

    train_pool = inspection["train_records"]
    test_pool = inspection["test_records"]
    if not train_pool:
        raise ValueError(f"No valid training images found under {dataset_root}")

    labels = [int(rec["class_idx"]) for rec in train_pool]
    train_idx, val_idx = _stratified_split_indices(labels, val_ratio=val_ratio, seed=seed)

    rows: list[dict[str, Any]] = []
    for idx in train_idx:
        rec = train_pool[idx]
        rows.append(
            {
                "filepath": _validate_relative_path(rec["filepath"]),
                "label": rec["label"],
                "class_idx": int(rec["class_idx"]),
                "split": "train",
            }
        )
    for idx in val_idx:
        rec = train_pool[idx]
        rows.append(
            {
                "filepath": _validate_relative_path(rec["filepath"]),
                "label": rec["label"],
                "class_idx": int(rec["class_idx"]),
                "split": "val",
            }
        )
    for rec in test_pool:
        rows.append(
            {
                "filepath": _validate_relative_path(rec["filepath"]),
                "label": rec["label"],
                "class_idx": int(rec["class_idx"]),
                "split": "test",
            }
        )

    with splits_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(SPLITS_CSV_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)

    return rows


def load_splits(splits_path: Path) -> list[dict[str, Any]]:
    """Load and validate split records from splits.csv."""
    path = Path(splits_path)
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != list(SPLITS_CSV_COLUMNS):
            raise ValueError(
                f"Invalid splits.csv columns {reader.fieldnames}; expected {list(SPLITS_CSV_COLUMNS)}"
            )
        rows: list[dict[str, Any]] = []
        for row in reader:
            rows.append(
                {
                    "filepath": _validate_relative_path(row["filepath"]),
                    "label": row["label"],
                    "class_idx": int(row["class_idx"]),
                    "split": row["split"],
                }
            )
    return rows


def get_transforms(img_size: int = IMG_SIZE) -> tuple[Any, Any]:
    """Build medically safe training and deterministic evaluation transforms."""
    from torchvision import transforms

    # Aggressive cropping is explicitly omitted so small tumors are never cropped out.
    train_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


def denormalize(
    tensor: Any,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> Any:
    """Reverse ImageNet channel normalization and clamp pixel values to [0, 1]."""
    if importlib.util.find_spec("torch") is not None:
        import torch

        if isinstance(tensor, torch.Tensor):
            mean_t = torch.tensor(mean, dtype=tensor.dtype, device=tensor.device)
            std_t = torch.tensor(std, dtype=tensor.dtype, device=tensor.device)
            if tensor.ndim == 3:
                mean_t = mean_t.view(3, 1, 1)
                std_t = std_t.view(3, 1, 1)
            elif tensor.ndim == 4:
                mean_t = mean_t.view(1, 3, 1, 1)
                std_t = std_t.view(1, 3, 1, 1)
            else:
                raise ValueError(f"Expected 3D or 4D tensor, got shape {tuple(tensor.shape)}")
            return (tensor.clone() * std_t + mean_t).clamp(0.0, 1.0)

    # Pure-Python fallback for 3-channel (C, H, W) nested sequences when torch is absent
    result = []
    for c_idx in range(3):
        channel = [
            [max(0.0, min(1.0, val * std[c_idx] + mean[c_idx])) for val in row]
            for row in tensor[c_idx]
        ]
        result.append(channel)
    return result


class BrainMRIDataset:
    """PyTorch-compatible dataset resolving relative split paths dynamically."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        dataset_root: Path,
        transform: Any = None,
    ) -> None:
        self.records = records
        self.dataset_root = Path(dataset_root)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[Any, int]:
        rec = self.records[idx]
        img_path = self.dataset_root / _validate_relative_path(rec["filepath"])
        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")
        if self.transform is not None:
            image_out = self.transform(rgb_img)
        else:
            image_out = rgb_img
        return image_out, int(rec["class_idx"])


def _seed_worker(worker_id: int) -> None:
    """Ensure deterministic worker RNG seeding in DataLoader."""
    import torch

    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    try:
        import numpy as np

        np.random.seed(worker_seed)
    except ImportError:
        pass


def create_dataloaders(
    dataset_root: Path,
    splits: list[dict[str, Any]],
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    img_size: int = IMG_SIZE,
    seed: int = SEED,
) -> tuple[Any, Any, Any]:
    """Build shared train, validation, and test PyTorch DataLoaders."""
    import torch
    from torch.utils.data import DataLoader

    train_tf, eval_tf = get_transforms(img_size=img_size)
    train_records = [r for r in splits if r["split"] == "train"]
    val_records = [r for r in splits if r["split"] == "val"]
    test_records = [r for r in splits if r["split"] == "test"]

    train_ds = BrainMRIDataset(train_records, dataset_root=dataset_root, transform=train_tf)
    val_ds = BrainMRIDataset(val_records, dataset_root=dataset_root, transform=eval_tf)
    test_ds = BrainMRIDataset(test_records, dataset_root=dataset_root, transform=eval_tf)

    generator = torch.Generator()
    generator.manual_seed(seed)
    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_seed_worker,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_seed_worker,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_seed_worker,
    )
    return train_loader, val_loader, test_loader
