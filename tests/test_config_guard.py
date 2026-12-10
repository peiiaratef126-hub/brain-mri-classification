"""Tests for centralized configuration constants and the Colab Runtime Guard."""

from __future__ import annotations

import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

from src import config


class TestConfigAndColabGuard(unittest.TestCase):
    """Validate immutable config contracts and local bandwidth guardrails."""

    def test_class_mapping_is_alphabetical_and_consistent(self) -> None:
        expected = {"glioma": 0, "meningioma": 1, "notumor": 2, "pituitary": 3}
        self.assertEqual(config.CLASS_TO_IDX, expected)
        self.assertEqual(list(config.CLASS_TO_IDX.keys()), sorted(config.CLASS_TO_IDX))
        self.assertEqual(
            config.IDX_TO_CLASS, {0: "glioma", 1: "meningioma", 2: "notumor", 3: "pituitary"}
        )
        self.assertEqual(config.NUM_CLASSES, 4)

    def test_shared_hyperparameters_and_paths(self) -> None:
        self.assertEqual(config.SEED, 42)
        self.assertEqual(config.IMG_SIZE, 224)
        self.assertEqual(config.BATCH_SIZE, 32)
        self.assertEqual(config.NUM_WORKERS, 2)
        self.assertAlmostEqual(config.VAL_RATIO, 0.2)
        self.assertEqual(config.IMAGENET_MEAN, (0.485, 0.456, 0.406))
        self.assertEqual(config.IMAGENET_STD, (0.229, 0.224, 0.225))
        self.assertEqual(config.NN_LR, 1e-3)
        self.assertEqual(config.CNN_LR, 1e-3)
        self.assertEqual(config.TRANSFER_STAGE1_LR, 1e-3)
        self.assertEqual(config.TRANSFER_STAGE2_LR, 1e-4)
        self.assertEqual(config.WEIGHT_DECAY, 1e-4)
        self.assertEqual(config.EARLY_STOPPING_PATIENCE, 5)
        self.assertEqual(config.LR_SCHEDULER_PATIENCE, 2)
        self.assertEqual(
            config.DRIVE_ARTIFACT_DIR,
            Path("/content/drive/MyDrive/brain-mri-classification/artifacts"),
        )
        self.assertFalse(config.SMOKE_TEST)
        self.assertFalse(config.FORCE_RETRAIN)

    def test_colab_runtime_guard_blocks_local_execution(self) -> None:
        with mock.patch.dict(sys.modules):
            sys.modules.pop("google.colab", None)
            with self.assertRaises(RuntimeError) as ctx:
                config.assert_colab_runtime()
            self.assertIn("Google Colab", str(ctx.exception))

    def test_colab_runtime_guard_allows_colab_environment(self) -> None:
        fake_colab = types.ModuleType("google.colab")
        with mock.patch.dict(sys.modules, {"google.colab": fake_colab}):
            config.assert_colab_runtime()

    def test_set_seed_updates_pythonhashseed(self) -> None:
        config.set_seed(123)
        self.assertEqual(os.environ.get("PYTHONHASHSEED"), "123")
        config.set_seed(config.SEED)
        self.assertEqual(os.environ.get("PYTHONHASHSEED"), "42")


if __name__ == "__main__":
    unittest.main()
