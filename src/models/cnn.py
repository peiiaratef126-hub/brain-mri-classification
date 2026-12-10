"""Role 3: Custom 4-block Convolutional Neural Network built from scratch."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.config import NUM_CLASSES


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Create a Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d(2) feature block."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2),
    )


class BrainTumorCNN(nn.Module):
    """Custom 4-block CNN with Global Average Pooling outputting raw 4-class logits."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        channels: tuple[int, ...] = (3, 32, 64, 128, 256),
        dropout_1: float = 0.4,
        dropout_2: float = 0.3,
    ) -> None:
        super().__init__()
        blocks = [
            _conv_block(in_ch, out_ch)
            for in_ch, out_ch in zip(channels[:-1], channels[1:])
        ]
        self.features = nn.Sequential(*blocks)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout_1),
            nn.Linear(channels[-1], 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return unnormalized logits of shape (B, num_classes)."""
        x = self.features(x)
        x = self.gap(x)
        return self.classifier(x)
