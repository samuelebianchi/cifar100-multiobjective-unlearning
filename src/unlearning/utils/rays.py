"""Preference rays [w_retain, w_forget]: random sampling for training, fixed rays for evaluation.

circle_points is taken from the original implementation (Navon et al., ICLR 2021,
https://github.com/AvivNavon/pareto-hypernetworks, MIT license).
"""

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
    """Sample a random preference ray [w_retain, w_forget] that sums to one.

    Args:
        alpha: Concentration of the Dirichlet distribution. If <= 0, w_retain is
            sampled uniformly in [0, 1] and w_forget is 1 - w_retain.
        device: Device of the returned tensor.

    Returns:
        Preference ray, shape (2,).
    """
    if alpha > 0:
        w_retain, w_forget = np.random.dirichlet((alpha, alpha))
    else:
        w_retain = np.random.uniform()
        w_forget = 1 - w_retain
    return torch.tensor([w_retain, w_forget], dtype=torch.float32, device=device)


def build_eval_rays(n_rays: int) -> np.ndarray:
    """Build the rays used for evaluation, ordered by increasing w_forget.

    The two extremes (1, 0) and (0, 1) plus n_rays evenly spaced interior rays.
    With the default n_rays=11 there are 13 rays in total.

    Args:
        n_rays: Number of interior rays.

    Returns:
        Array of shape (n_rays + 2, 2), one ray [w_retain, w_forget] per row.
    """
    only_retain = np.array([[1.0, 0.0]])
    only_forget = np.array([[0.0, 1.0]])

    # Interior rays on the quarter circle, kept 0.1 rad away from the two axes
    # so that they do not coincide with the extremes
    interior = circle_points(n_rays, min_angle=0.1, max_angle=np.pi / 2 - 0.1)

    return np.vstack([only_retain, interior, only_forget])