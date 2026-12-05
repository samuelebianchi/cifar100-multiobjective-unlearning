"""Preference rays [w_retain, w_forget]: random sampling for training, fixed rays for evaluation."""

from __future__ import annotations

import numpy as np
import torch


def circle_points(K, min_angle=None, max_angle=None):
    # generate evenly distributed preference vector
    ang0 = 1e-6 if min_angle is None else min_angle
    ang1 = np.pi / 2 - ang0 if max_angle is None else max_angle
    angles = np.linspace(ang0, ang1, K, endpoint=True)
    x = np.cos(angles)
    y = np.sin(angles)
    return np.c_[x, y]


def sample_ray(alpha: float, device: torch.device) -> torch.Tensor:
    """Sample a random preference ray.

    Args:
        alpha: Concentration of the Dirichlet distribution; if <= 0 the first weight is
            sampled uniformly in [0, 1].
        device: Device of the returned tensor.

    Returns:
        Preference ray of shape ``(2,)`` that sums to one.
    """
    if alpha > 0:
        r = np.random.dirichlet((alpha, alpha)).astype(np.float32)
    else:
        a = np.random.uniform()
        r = np.array([a, 1 - a], dtype=np.float32)
    return torch.from_numpy(r).to(device)


def build_eval_rays(n_rays: int) -> np.ndarray:
    """Evaluation rays ``[w_retain, w_forget]``, ordered by increasing ``w_forget``.

    The two extremes (1, 0) and (0, 1) plus ``n_rays`` evenly spaced interior rays (with the
    default ``n_rays=11`` they are the 13 rays of the experiments).

    Args:
        n_rays: Number of interior rays.

    Returns:
        Array of shape ``(n_rays + 2, 2)``.
    """
    return np.vstack(
        [
            [1.0, 0.0],
            circle_points(n_rays, min_angle=0.1, max_angle=np.pi / 2 - 0.1),
            [0.0, 1.0],
        ]
    )
