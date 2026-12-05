"""Target network: the torchvision ResNet18 (CIFAR stem), called with external weights.

Adapted from the ResNet target of the original implementation (Navon et al., ICLR 2021,
https://github.com/AvivNavon/pareto-hypernetworks, MIT license).
"""

from __future__ import annotations

import torch
from torch import nn
from torch.func import functional_call
from torchvision import models


def build_reference_resnet18(num_classes: int = 100) -> nn.Module:
    """Build a standard torchvision ResNet18 with a CIFAR stem.

    The 7x7/stride-2 convolution and the max-pool are replaced by a 3x3/stride-1 convolution
    (better suited to 32x32 inputs). Used for pre-training and as the source of parameter
    names and shapes.

    Args:
        num_classes: Number of output classes.

    Returns:
        A randomly initialised ResNet18.
    """
    net = models.resnet18(num_classes=num_classes)
    net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    return net


def get_layer_to_shape(num_classes: int = 100) -> dict[str, torch.Size]:
    """Map every parameter name of the target ResNet18 to its shape.

    Names are those of ``named_parameters()`` of the torchvision model.

    Args:
        num_classes: Number of output classes.

    Returns:
        Ordered dictionary ``{param name: shape}``.
    """
    ref = build_reference_resnet18(num_classes)
    return {n: p.shape for n, p in ref.named_parameters()}


def forward_with_weights(
    net: nn.Module, x: torch.Tensor, weights: dict[str, torch.Tensor]
) -> torch.Tensor:
    """Run a standard ``nn.Module`` using the given weights instead of its own parameters.

    Args:
        net: The target network (e.g. the output of `build_reference_resnet18`).
        x: Input images, shape ``(B, 3, H, W)``.
        weights: Parameter name -> tensor produced by the hypernetwork.

    Returns:
        Logits, shape ``(B, num_classes)``.
    """
    return functional_call(net, weights, (x,))
