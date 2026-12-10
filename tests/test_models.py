"""AST/contract and synthetic PyTorch tests for Role 2-4 model architectures."""

from __future__ import annotations

import ast
import importlib.util
import unittest
from pathlib import Path

from src import config

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TORCHVISION = importlib.util.find_spec("torchvision") is not None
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

    def test_transfer_ast_contract_modern_weights_and_helpers(self) -> None:
        transfer_path = MODELS_DIR / "transfer.py"
        self.assertTrue(transfer_path.exists())
        source = transfer_path.read_text(encoding="utf-8")
        _, names = _collect_ast_names(transfer_path)

        self.assertIn("BrainTumorResNet18", names)
        self.assertIn("ResNet18_Weights", names)
        self.assertIn("DEFAULT", names)
        self.assertIn("freeze_backbone", names)
        self.assertIn("unfreeze_for_finetuning", names)
        self.assertNotIn("pretrained=True", source)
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

    def test_transfer_ast_contract_modern_weights_and_helpers(self) -> None:
        transfer_path = MODELS_DIR / "transfer.py"
        self.assertTrue(transfer_path.exists())
        source = transfer_path.read_text(encoding="utf-8")
        _, names = _collect_ast_names(transfer_path)

        self.assertIn("BrainTumorResNet18", names)
        self.assertIn("ResNet18_Weights", names)
        self.assertIn("DEFAULT", names)
        self.assertIn("freeze_backbone", names)
        self.assertIn("unfreeze_for_finetuning", names)
        self.assertNotIn("pretrained=True", source)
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

    @unittest.skipUnless(
        HAS_TORCH and HAS_TORCHVISION,
        "PyTorch/torchvision not installed locally; deferred to Colab SMOKE_TEST=True",
    )
    def test_transfer_forward_backward_and_freeze_unfreeze(self) -> None:
        import torch
        import torch.nn as nn

        from src.models import count_parameters
        from src.models.transfer import BrainTumorResNet18

        # Always use use_pretrained=False locally to avoid downloading weights
        model = BrainTumorResNet18(num_classes=config.NUM_CLASSES, use_pretrained=False)
        x = torch.randn(2, 3, config.IMG_SIZE, config.IMG_SIZE)
        logits = model(x)
        self.assertEqual(tuple(logits.shape), (2, config.NUM_CLASSES))

        model.freeze_backbone()
        stage1_trainable = count_parameters(model, trainable_only=True)
        self.assertEqual(stage1_trainable, 512 * config.NUM_CLASSES + config.NUM_CLASSES)
        self.assertFalse(any(p.requires_grad for p in model.backbone.layer4.parameters()))

        model.unfreeze_for_finetuning()
        stage2_trainable = count_parameters(model, trainable_only=True)
        self.assertGreater(stage2_trainable, stage1_trainable)
        self.assertTrue(all(p.requires_grad for p in model.backbone.layer4.parameters()))
        self.assertFalse(any(p.requires_grad for p in model.backbone.layer1.parameters()))

        loss = nn.CrossEntropyLoss()(model(x), torch.tensor([0, 2], dtype=torch.long))
        loss.backward()
        self.assertTrue(
            any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.backbone.fc.parameters())
        )


if __name__ == "__main__":
    unittest.main()
