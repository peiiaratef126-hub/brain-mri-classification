"""Tests for Role 1 dataset discovery, cleaning, relative-path splits, and DataLoaders."""

from __future__ import annotations

import ast
import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from src import config, dataset

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TORCHVISION = importlib.util.find_spec("torchvision") is not None


def _create_synthetic_dataset(root: Path, per_class_train: int = 5, per_class_test: int = 2) -> Path:
    """Create a synthetic Training/Testing directory tree with grayscale & RGB scans."""
    for split_name, count in (("Training", per_class_train), ("Testing", per_class_test)):
        for class_name, class_idx in config.CLASS_TO_IDX.items():
            class_dir = root / split_name / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(count):
                mode = "L" if idx % 2 == 0 else "RGB"
                color = (30 + class_idx * 40 + idx * 5) if mode == "L" else (
                    40 + class_idx * 30,
                    60 + idx * 10,
                    80 + class_idx * 20,
                )
                img = Image.new(mode, (64, 64), color=color)
                img.save(class_dir / f"{class_name}_{idx}.jpg")
    return root


class TestDatasetPipelineLocal(unittest.TestCase):
    """Standard-library and Pillow tests that execute with zero ML downloads."""

    def test_download_dataset_blocked_outside_colab(self) -> None:
        with mock.patch.dict(sys.modules):
            sys.modules.pop("google.colab", None)
            with self.assertRaises(RuntimeError):
                dataset.download_dataset()

    def test_dynamic_rglob_finds_nested_training_and_testing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            nested = root / "kaggle_archive" / "v1"
            _create_synthetic_dataset(nested, per_class_train=2, per_class_test=1)

            training_dir, testing_dir = dataset.find_dataset_dirs(root)
            self.assertEqual(training_dir, nested / "Training")
            self.assertEqual(testing_dir, nested / "Testing")

    def test_cleaning_detects_corrupted_and_duplicate_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _create_synthetic_dataset(root, per_class_train=3, per_class_test=1)

            # Corrupt file
            bad_file = root / "Training" / "glioma" / "corrupt.jpg"
            bad_file.write_bytes(b"not-a-valid-jpeg-image")

            # Exact duplicate file
            orig = root / "Training" / "meningioma" / "meningioma_0.jpg"
            dup = root / "Training" / "meningioma" / "meningioma_dup.jpg"
            dup.write_bytes(orig.read_bytes())

            report = dataset.inspect_and_clean_dataset(root)
            self.assertEqual(report["corrupted_count"], 1)
            self.assertIn("Training/glioma/corrupt.jpg", report["corrupted_files"])
            self.assertGreaterEqual(report["byte_duplicate_count"], 1)
            self.assertGreaterEqual(report["perceptual_duplicate_count"], 1)

    def test_stratified_split_is_80_20_with_relative_paths_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            data_root = _create_synthetic_dataset(
                tmp_path / "dataset", per_class_train=5, per_class_test=2
            )
            artifact_dir = tmp_path / "artifacts"

            rows = dataset.create_or_load_splits(
                dataset_root=data_root,
                artifact_dir=artifact_dir,
                val_ratio=0.2,
                seed=config.SEED,
            )

            splits_csv = artifact_dir / "splits.csv"
            self.assertTrue(splits_csv.exists())

            with splits_csv.open("r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                self.assertEqual(
                    reader.fieldnames, ["filepath", "label", "class_idx", "split"]
                )
                csv_rows = list(reader)

            self.assertEqual(len(csv_rows), len(rows))
            train_rows = [r for r in csv_rows if r["split"] == "train"]
            val_rows = [r for r in csv_rows if r["split"] == "val"]
            test_rows = [r for r in csv_rows if r["split"] == "test"]

            # 5 per class * 4 classes = 20 -> 16 train (80%), 4 val (20%), plus 8 test
            self.assertEqual(len(train_rows), 16)
            self.assertEqual(len(val_rows), 4)
            self.assertEqual(len(test_rows), 8)

            # Every class has exact 4 train and 1 val
            for cls_name in config.CLASS_TO_IDX:
                self.assertEqual(sum(1 for r in train_rows if r["label"] == cls_name), 4)
                self.assertEqual(sum(1 for r in val_rows if r["label"] == cls_name), 1)
                self.assertEqual(sum(1 for r in test_rows if r["label"] == cls_name), 2)

            # Verify relative paths resolve cleanly and match CLASS_TO_IDX
            for r in csv_rows:
                self.assertFalse(Path(r["filepath"]).is_absolute())
                self.assertTrue((data_root / r["filepath"]).exists())
                self.assertEqual(int(r["class_idx"]), config.CLASS_TO_IDX[r["label"]])

            # Idempotent reload
            reloaded = dataset.create_or_load_splits(
                dataset_root=data_root, artifact_dir=artifact_dir
            )
            self.assertEqual(len(reloaded), len(csv_rows))

    def test_dataset_rgb_conversion_and_denormalize_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            data_root = _create_synthetic_dataset(Path(tmpdir), per_class_train=2, per_class_test=1)
            artifact_dir = Path(tmpdir) / "artifacts"
            rows = dataset.create_or_load_splits(data_root, artifact_dir)
            ds = dataset.BrainMRIDataset(rows, dataset_root=data_root, transform=None)

            img, label_idx = ds[0]
            self.assertEqual(img.mode, "RGB")
            self.assertIn(label_idx, range(config.NUM_CLASSES))

            # Pure-Python denormalize round-trip
            norm_sample = [
                [[(0.5 - m) / s]]
                for m, s in zip(config.IMAGENET_MEAN, config.IMAGENET_STD)
            ]
            denorm = dataset.denormalize(norm_sample)
            for c in range(3):
                self.assertAlmostEqual(denorm[c][0][0], 0.5, places=6)

    def test_ast_contract_no_aggressive_crop_and_uses_stratified_split(self) -> None:
        source = Path(dataset.__file__).read_text(encoding="utf-8")
        self.assertNotIn("RandomResizedCrop", source)
        self.assertNotIn("RandomCrop", source)
        tree = ast.parse(source)
        names = {
            node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
        } | {
            node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
        }
        self.assertIn("StratifiedShuffleSplit", names)
        self.assertIn("verify", names)
        self.assertIn("rglob", names)


class TestDatasetPipelineTorch(unittest.TestCase):
    """PyTorch / TorchVision DataLoader tests (executed when torch is installed)."""

    @unittest.skipUnless(
        HAS_TORCH and HAS_TORCHVISION,
        "PyTorch/torchvision not installed locally; deferred to Colab SMOKE_TEST=True",
    )
    def test_dataloaders_batch_shape_and_tensor_denormalize(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            data_root = _create_synthetic_dataset(
                tmp_path / "data", per_class_train=5, per_class_test=2
            )
            splits = dataset.create_or_load_splits(data_root, tmp_path / "artifacts")
            train_loader, val_loader, test_loader = dataset.create_dataloaders(
                dataset_root=data_root,
                splits=splits,
                batch_size=4,
                num_workers=0,
            )

            xb, yb = next(iter(train_loader))
            self.assertEqual(tuple(xb.shape), (4, 3, 224, 224))
            self.assertEqual(tuple(yb.shape), (4,))
            self.assertEqual(len(val_loader.dataset), 4)
            self.assertEqual(len(test_loader.dataset), 8)

            # Denormalize round-trip on a batch tensor
            raw = torch.rand(2, 3, 8, 8)
            mean = torch.tensor(config.IMAGENET_MEAN).view(1, 3, 1, 1)
            std = torch.tensor(config.IMAGENET_STD).view(1, 3, 1, 1)
            normalized = (raw - mean) / std
            restored = dataset.denormalize(normalized)
            self.assertTrue(torch.allclose(raw, restored, atol=1e-5))
            self.assertGreaterEqual(float(restored.min()), 0.0)
            self.assertLessEqual(float(restored.max()), 1.0)


if __name__ == "__main__":
    unittest.main()
