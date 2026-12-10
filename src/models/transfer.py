"""Role 4: ResNet18 Transfer Learning model with two-stage freeze/fine-tuning."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

from src.config import NUM_CLASSES


class BrainTumorResNet18(nn.Module):
    """ResNet18 backbone with custom 4-class classification head outputting raw logits."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        use_pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if use_pretrained else None
        self.backbone = resnet18(weights=weights)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

    def freeze_backbone(self) -> None:
        """Freeze all backbone layers except the classification head (Stage 1)."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.backbone.fc.parameters():
            param.requires_grad = True

    def unfreeze_for_finetuning(self) -> None:
        """Keep early layers frozen and unfreeze layer4 + fc for Stage 2 fine-tuning."""
        self.freeze_backbone()
        for param in self.backbone.layer4.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return unnormalized logits of shape (B, num_classes)."""
        return self.backbone(x)
