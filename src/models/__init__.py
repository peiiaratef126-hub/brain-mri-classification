"""Model package exports and shared parameter utilities."""

from __future__ import annotations

from typing import Any

__all__ = [
    "BrainTumorNN",
    "count_parameters",
]


def count_parameters(model: Any, trainable_only: bool = False) -> int:
    """Count total or trainable scalar parameters in a PyTorch module."""
    return sum(
        p.numel() for p in model.parameters() if (not trainable_only or p.requires_grad)
    )


def __getattr__(name: str) -> Any:
    """Lazily export model classes so local stdlib checks work without torch."""
    if name == "BrainTumorNN":
        from src.models.nn import BrainTumorNN

        return BrainTumorNN
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
