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

from src import config, train

HAS_TORCH = importlib.util.find_spec("torch") is not None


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


if __name__ == "__main__":
    unittest.main()
