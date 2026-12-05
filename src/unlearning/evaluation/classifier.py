"""Evaluation of a standard classifier (a plain ResNet18 that owns its weights)."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader


@torch.no_grad()
def test_acc(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """Compute the classification accuracy of a model.

    Args:
        model: Model to evaluate (put in eval mode).
        loader: Data loader yielding ``(images, labels)``.
        device: Device where the evaluation runs.

    Returns:
        Fraction of correctly classified samples.
    """
    model.eval()
    ok = n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        ok += model(x).argmax(1).eq(y).sum().item()
        n += len(y)
    return ok / n
