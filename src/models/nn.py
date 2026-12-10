"""Role 2: Baseline Multi-Layer Perceptron (MLP) with adaptive spatial downsampling."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.config import NUM_CLASSES


class BrainTumorNN(nn.Module):
    """MLP baseline consuming (B, 3, 224, 224) MRI batches and outputting raw 4-class logits."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pool_size: int = 32,
        dropout_1: float = 0.4,
        dropout_2: float = 0.3,
    ) -> None:
        super().__init__()
        in_features = 3 * pool_size * pool_size
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d((pool_size, pool_size)),
            nn.Flatten(),
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_1),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return unnormalized logits of shape (B, num_classes); no Softmax applied."""
        return self.net(x)
