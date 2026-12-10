"""Tests for unified AMP training engine, idempotency, guards, and smoke test."""

from __future__ import annotations

import ast
import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from src import config, evaluate, train

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


def _write_dummy_eval_artifacts(
    art_dir: Path,
    dataset_root: Path | None = None,
) -> None:
    """Create synthetic Drive history JSON and prediction CSV artifacts for 3 models."""
    specs = {
        "nn": {
            "param_count": 1707268,
            "train_time_sec": 12.0,
            "preds": [
                # (filepath, y_true, y_pred, probs)
                ("Testing/glioma/g0.jpg", 0, 2, [0.20, 0.10, 0.65, 0.05]),  # Clinical FN!
                ("Testing/meningioma/m0.jpg", 1, 1, [0.10, 0.75, 0.10, 0.05]),
                ("Testing/notumor/n0.jpg", 2, 2, [0.05, 0.05, 0.85, 0.05]),
                ("Testing/pituitary/p0.jpg", 3, 3, [0.05, 0.05, 0.10, 0.80]),
            ],
        },
        "cnn": {
            "param_count": 421500,
            "train_time_sec": 20.5,
            "preds": [
                ("Testing/glioma/g0.jpg", 0, 0, [0.80, 0.10, 0.05, 0.05]),
                ("Testing/meningioma/m0.jpg", 1, 0, [0.55, 0.35, 0.05, 0.05]),
                ("Testing/notumor/n0.jpg", 2, 2, [0.05, 0.05, 0.85, 0.05]),
                ("Testing/pituitary/p0.jpg", 3, 3, [0.05, 0.05, 0.05, 0.85]),
            ],
        },
        "transfer": {
            "param_count": 11178564,
            "train_time_sec": 28.0,
            "preds": [
                ("Testing/glioma/g0.jpg", 0, 0, [0.92, 0.03, 0.02, 0.03]),
                ("Testing/meningioma/m0.jpg", 1, 1, [0.04, 0.90, 0.03, 0.03]),
                ("Testing/notumor/n0.jpg", 2, 2, [0.02, 0.02, 0.94, 0.02]),
                ("Testing/pituitary/p0.jpg", 3, 3, [0.01, 0.02, 0.02, 0.95]),
            ],
        },
    }

    for model_key, spec in specs.items():
        history = {
            "model_name": model_key,
            "train_loss": [0.9, 0.5],
            "val_loss": [0.85, 0.45],
            "train_acc": [0.6, 0.85],
            "val_acc": [0.65, 0.88],
            "param_count": spec["param_count"],
            "train_time_sec": spec["train_time_sec"],
        }
        if model_key == "transfer":
            history["stage_boundary_epoch"] = 1
        (art_dir / f"history_{model_key}.json").write_text(
            json.dumps(history), encoding="utf-8"
        )

        pred_path = art_dir / f"test_preds_{model_key}.csv"
        with pred_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(train.PRED_CSV_COLUMNS))
            writer.writeheader()
            for fp, yt, yp, probs in spec["preds"]:
                if dataset_root is not None:
                    img_file = dataset_root / fp
                    img_file.parent.mkdir(parents=True, exist_ok=True)
                    Image.new("RGB", (32, 32), color=(100, 120, 140)).save(img_file)
                writer.writerow(
                    {
                        "filepath": fp,
                        "y_true": yt,
                        "y_pred": yp,
                        "prob_0": probs[0],
                        "prob_1": probs[1],
                        "prob_2": probs[2],
                        "prob_3": probs[3],
                    }
                )


class TestTrainEngineStaticAndLocal(unittest.TestCase):
    """Standard-library and AST verification tests runnable without PyTorch."""

    def test_full_training_blocked_outside_colab(self) -> None:
        with mock.patch.dict(sys.modules):
            sys.modules.pop("google.colab", None)
            with self.assertRaises(RuntimeError):
                train.train_model(
                    model_name="nn",
                    model_fn=lambda: None,
                    train_loader=[],
                    val_loader=[],
                    test_loader=[],
                    lr=config.NN_LR,
                    smoke_test=False,
                )
            with self.assertRaises(RuntimeError):
                train.train_transfer_two_stage(
                    model_fn=lambda: None,
                    train_loader=[],
                    val_loader=[],
                    test_loader=[],
                    smoke_test=False,
                )

    def test_artifact_paths_and_idempotency_skip_without_torch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            art_dir = Path(tmpdir)
            self.assertFalse(train.artifacts_exist("nn", artifact_dir=art_dir))

            paths = train.get_artifact_paths("nn", artifact_dir=art_dir)
            paths["checkpoint"].write_bytes(b"fake-ckpt")
            paths["predictions"].write_text(
                "filepath,y_true,y_pred,prob_0,prob_1,prob_2,prob_3\n",
                encoding="utf-8",
            )
            cached_history = {
                "model_name": "nn",
                "train_loss": [0.9],
                "val_loss": [0.8],
                "train_acc": [0.6],
                "val_acc": [0.65],
                "param_count": 1234,
                "train_time_sec": 0.5,
            }
            paths["history"].write_text(json.dumps(cached_history), encoding="utf-8")

            self.assertTrue(train.artifacts_exist("nn", artifact_dir=art_dir))

            def _should_not_instantiate() -> None:
                raise AssertionError("model_fn must not be called when skipping cached artifacts")

            # Smoke-test call with force_retrain=False returns cached history without importing torch
            result = train.train_model(
                model_name="nn",
                model_fn=_should_not_instantiate,
                train_loader=[],
                val_loader=[],
                test_loader=[],
                lr=config.NN_LR,
                artifact_dir=art_dir,
                smoke_test=True,
                force_retrain=False,
            )
            self.assertEqual(result, cached_history)

    def test_early_stopping_and_vram_cleanup_helper(self) -> None:
        stopper = train.EarlyStopping(patience=2)
        self.assertTrue(stopper.step(1.0))
        self.assertFalse(stopper.should_stop)
        self.assertFalse(stopper.step(1.1))
        self.assertFalse(stopper.should_stop)
        self.assertFalse(stopper.step(1.2))
        self.assertTrue(stopper.should_stop)

        # Should run cleanly on CPU without torch
        train.release_vram()

    def test_train_ast_contract_amp_scheduler_and_cleanup(self) -> None:
        source = Path(train.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        names = {
            node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
        } | {
            node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
        }

        for required in (
            "autocast",
            "GradScaler",
            "AdamW",
            "ReduceLROnPlateau",
            "CrossEntropyLoss",
            "empty_cache",
            "collect",
            "assert_colab_runtime",
        ):
            self.assertIn(required, names)

    def test_evaluate_artifacts_computes_metrics_tumor_recall_and_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            art_dir = Path(tmpdir)
            _write_dummy_eval_artifacts(art_dir)

            report = evaluate.evaluate_models(
                artifact_dir=art_dir,
                dataset_root=None,
                render_plots=False,
            )

            comp_csv = art_dir / "model_comparison.csv"
            self.assertTrue(comp_csv.exists())
            with comp_csv.open("r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                self.assertEqual(
                    reader.fieldnames, list(evaluate.COMPARISON_CSV_COLUMNS)
                )
                csv_rows = list(reader)
            self.assertEqual(len(csv_rows), 3)

            by_key = {row["model_key"]: row for row in report["comparison_rows"]}
            # NN missed 1 glioma as notumor -> min_tumor_recall = 0.0, tumor_missed_as_notumor = 1
            self.assertAlmostEqual(by_key["nn"]["test_accuracy"], 0.75)
            self.assertAlmostEqual(by_key["nn"]["min_tumor_recall"], 0.0)
            self.assertAlmostEqual(by_key["nn"]["binary_tumor_recall"], 2 / 3, places=5)
            self.assertEqual(by_key["nn"]["tumor_missed_as_notumor"], 1)

            # Transfer Learning got all 4 right
            self.assertAlmostEqual(by_key["transfer"]["test_accuracy"], 1.0)
            self.assertAlmostEqual(by_key["transfer"]["macro_f1"], 1.0)
            self.assertAlmostEqual(by_key["transfer"]["min_tumor_recall"], 1.0)
            self.assertEqual(by_key["transfer"]["tumor_missed_as_notumor"], 0)
            self.assertEqual(report["best_model"]["model_key"], "transfer")
            self.assertIn("Transfer Learning (ResNet18)", report["markdown_table"])

    def test_evaluate_ast_decoupled_from_torch_and_uses_denormalize(self) -> None:
        source = Path(evaluate.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        }
        self.assertNotIn("torch", imported)
        self.assertIn("denormalize", source)
        self.assertIn("comparison_curves.png", source)
        self.assertIn("confusion_matrix_", source)
        self.assertIn("error_analysis_", source)


class TestTrainEngineTorch(unittest.TestCase):
    """Synthetic PyTorch 1-epoch smoke test and idempotency tests."""

    @unittest.skipUnless(
        HAS_TORCH,
        "PyTorch not installed locally; deferred to Colab SMOKE_TEST=True",
    )
    def test_smoke_test_writes_valid_artifacts_and_skips_when_cached(self) -> None:
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        from src.models.nn import BrainTumorNN

        x = torch.randn(6, 3, config.IMG_SIZE, config.IMG_SIZE)
        y = torch.tensor([0, 1, 2, 3, 0, 1], dtype=torch.long)
        loader = DataLoader(TensorDataset(x, y), batch_size=3, shuffle=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            art_dir = Path(tmpdir)
            history = train.train_model(
                model_name="nn",
                model_fn=lambda: BrainTumorNN(num_classes=config.NUM_CLASSES),
                train_loader=loader,
                val_loader=loader,
                test_loader=loader,
                lr=config.NN_LR,
                artifact_dir=art_dir,
                smoke_test=True,
                force_retrain=True,
            )

            self.assertEqual(history["model_name"], "nn")
            self.assertEqual(history["epochs_ran"], 1)
            self.assertTrue(history["smoke_test"])
            for key in train.HISTORY_REQUIRED_KEYS:
                self.assertIn(key, history)

            paths = train.get_artifact_paths("nn", artifact_dir=art_dir)
            self.assertTrue(all(p.exists() for p in paths.values()))

            with paths["predictions"].open("r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                self.assertEqual(reader.fieldnames, list(train.PRED_CSV_COLUMNS))
                pred_rows = list(reader)
            self.assertEqual(len(pred_rows), 6)

            # Verify FORCE_RETRAIN=False idempotent skip
            cached = train.train_model(
                model_name="nn",
                model_fn=lambda: (_ for _ in ()).throw(AssertionError("should skip")),
                train_loader=loader,
                val_loader=loader,
                test_loader=loader,
                lr=config.NN_LR,
                artifact_dir=art_dir,
                smoke_test=True,
                force_retrain=False,
            )
            self.assertEqual(cached["param_count"], history["param_count"])

    @unittest.skipUnless(
        HAS_MATPLOTLIB,
        "matplotlib not installed locally; plot rendering deferred to Colab SMOKE_TEST=True",
    )
    def test_evaluate_renders_curves_confusion_matrices_and_error_grids(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            art_dir = tmp_path / "artifacts"
            data_root = tmp_path / "dataset"
            art_dir.mkdir(parents=True, exist_ok=True)
            _write_dummy_eval_artifacts(art_dir, dataset_root=data_root)

            evaluate.evaluate_models(
                artifact_dir=art_dir,
                dataset_root=data_root,
                render_plots=True,
            )

            self.assertTrue((art_dir / "comparison_curves.png").exists())
            for model_key in evaluate.MODEL_ORDER:
                self.assertTrue((art_dir / f"confusion_matrix_{model_key}.png").exists())
                self.assertTrue((art_dir / f"error_analysis_{model_key}.png").exists())


if __name__ == "__main__":
    unittest.main()
