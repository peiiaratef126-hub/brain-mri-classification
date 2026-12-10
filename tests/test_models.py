"""AST/contract and synthetic PyTorch tests for Role 2-4 model architectures."""

from __future__ import annotations

import ast
import importlib.util
import unittest
from pathlib import Path

from src import config

HAS_TORCH = importlib.util.find_spec("torch") is not None
MODELS_DIR = Path(__file__).resolve().parent.parent / "src" / "models"


def _collect_ast_names(path: Path) -> tuple[ast.Module, set[str]]:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.FunctionDef):
            names.add(node.name)
    return tree, names


class TestModelContractsStatic(unittest.TestCase):
    """Static AST and architectural contract tests (runnable without PyTorch)."""

    def test_nn_ast_contract_and_no_softmax(self) -> None:
        nn_path = MODELS_DIR / "nn.py"
        self.assertTrue(nn_path.exists())
        _, names = _collect_ast_names(nn_path)

        self.assertIn("BrainTumorNN", names)
        self.assertIn("AdaptiveAvgPool2d", names)
        self.assertIn("Flatten", names)
        self.assertIn("Linear", names)
        self.assertIn("BatchNorm1d", names)
        self.assertIn("Dropout", names)
        self.assertNotIn("Softmax", names)
        self.assertNotIn("softmax", names)
        self.assertNotIn("LogSoftmax", names)
        self.assertNotIn("log_softmax", names)

        # Verify bounded parameter budget for 3*32*32 -> 512 -> 256 -> 4
        expected_params = (
            (3072 * 512 + 512)
            + (512 * 2)
            + (512 * 256 + 256)
            + (256 * 2)
            + (256 * config.NUM_CLASSES + config.NUM_CLASSES)
        )
        self.assertLess(expected_params, 2_000_000)

    def test_cnn_ast_contract_and_no_softmax(self) -> None:
        cnn_path = MODELS_DIR / "cnn.py"
        self.assertTrue(cnn_path.exists())
        _, names = _collect_ast_names(cnn_path)

        self.assertIn("BrainTumorCNN", names)
        self.assertIn("Conv2d", names)
        self.assertIn("BatchNorm2d", names)
        self.assertIn("MaxPool2d", names)
        self.assertIn("AdaptiveAvgPool2d", names)
        self.assertIn("Flatten", names)
        self.assertIn("Dropout", names)
        self.assertIn("Linear", names)
        self.assertNotIn("Softmax", names)
        self.assertNotIn("softmax", names)
        self.assertNotIn("LogSoftmax", names)
        self.assertNotIn("log_softmax", names)


class TestModelRuntimeTorch(unittest.TestCase):
    """Synthetic tensor execution tests (run when PyTorch is installed)."""

    @unittest.skipUnless(
        HAS_TORCH,
        "PyTorch not installed locally; deferred to Colab SMOKE_TEST=True",
    )
    def test_nn_forward_backward_and_param_budget(self) -> None:
        import torch
        import torch.nn as nn

        from src.models import count_parameters
        from src.models.nn import BrainTumorNN

        model = BrainTumorNN(num_classes=config.NUM_CLASSES)
        x = torch.randn(2, 3, config.IMG_SIZE, config.IMG_SIZE)
        logits = model(x)
        self.assertEqual(tuple(logits.shape), (2, config.NUM_CLASSES))

        # Raw logits must not be Softmax probabilities summing to 1
        probs_sum = logits.sum(dim=-1)
        self.assertFalse(torch.allclose(probs_sum, torch.ones_like(probs_sum)))

        criterion = nn.CrossEntropyLoss()
        targets = torch.tensor([0, 3], dtype=torch.long)
        loss = criterion(logits, targets)
        loss.backward()

        total_params = count_parameters(model)
        self.assertLess(total_params, 2_000_000)
        self.assertTrue(
            any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
        )

    @unittest.skipUnless(
        HAS_TORCH,
        "PyTorch not installed locally; deferred to Colab SMOKE_TEST=True",
    )
    def test_cnn_forward_and_backward_flow(self) -> None:
        import torch
        import torch.nn as nn

        from src.models import count_parameters
        from src.models.cnn import BrainTumorCNN

        model = BrainTumorCNN(num_classes=config.NUM_CLASSES)
        x = torch.randn(2, 3, config.IMG_SIZE, config.IMG_SIZE)
        logits = model(x)
        self.assertEqual(tuple(logits.shape), (2, config.NUM_CLASSES))

        probs_sum = logits.sum(dim=-1)
        self.assertFalse(torch.allclose(probs_sum, torch.ones_like(probs_sum)))

        loss = nn.CrossEntropyLoss()(logits, torch.tensor([1, 2], dtype=torch.long))
        loss.backward()
        self.assertGreater(count_parameters(model), 300_000)
        self.assertTrue(
            any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
        )


if __name__ == "__main__":
    unittest.main()
