"""Hypernetwork that maps a preference ray to the weights of the target ResNet18.

Adapted from the ResNet hypernetwork of the original implementation (Navon et al., ICLR 2021,
https://github.com/AvivNavon/pareto-hypernetworks, MIT license).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def chunks_for(n_params: int, num_ws: int, w_dim: int) -> int:
    """Number of chunks the hypernetwork needs to generate ``n_params`` weights.

    Args:
        n_params: Total number of parameters of the target network.
        num_ws: Number of W matrices of the hypernetwork.
        w_dim: Output dimension of each W matrix.

    Returns:
        Smallest number of chunks whose total capacity is at least ``n_params``.
    """
    return math.ceil(n_params / (num_ws * w_dim))


class ResnetHyper(nn.Module):
    """Hypernetwork that maps a preference ray to the flat weights of the target ResNet18."""

    def __init__(
        self,
        layer_to_shape: dict[str, torch.Size],
        preference_dim: int = 2,
        preference_embedding_dim: int = 32,
        hidden_dim: int = 100,
        num_chunks: int | None = None,
        chunk_embedding_dim: int = 64,
        num_ws: int = 11,
        w_dim: int = 10000,
        w_init_std: float = 0.1,
    ) -> None:
        """Initialise the hypernetwork.

        Args:
            layer_to_shape: Name -> shape of every tensor the target network needs.
            preference_dim: Number of objectives (here: retain, forget).
            preference_embedding_dim: Size of the preference embedding.
            hidden_dim: Width of the hidden layers of the MLP.
            num_chunks: Chunks fed to the MLP; if None, the minimum number needed.
            chunk_embedding_dim: Size of the chunk embedding.
            num_ws: Number of W matrices.
            w_dim: Output dimension of each W matrix row block.
            w_init_std: Std of the W initialisation

        Raises:
            AssertionError: If the capacity of the hypernetwork is smaller than the number
                of target parameters.
        """
        super().__init__()
        self.layer_to_shape = layer_to_shape
        n_target = sum(s.numel() for s in layer_to_shape.values())
        if num_chunks is None:
            num_chunks = chunks_for(n_target, num_ws, w_dim)
        assert num_chunks * num_ws * w_dim >= n_target, (
            f"hypernet capacity {num_chunks * num_ws * w_dim} < target params {n_target}"
        )
        self.num_chunks = num_chunks
        self.preference_embedding_dim = preference_embedding_dim

        self.chunk_embedding_matrix = nn.Embedding(num_chunks, chunk_embedding_dim)
        self.preference_embedding_matrix = nn.Embedding(preference_dim, preference_embedding_dim)
        self.fc = nn.Sequential(
            nn.Linear(preference_embedding_dim + chunk_embedding_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.ws = nn.ParameterList(
            [nn.Parameter(torch.randn(w_dim, hidden_dim)) for _ in range(num_ws)]
        )

        nn.init.normal_(self.preference_embedding_matrix.weight, mean=0.0, std=0.1)
        nn.init.normal_(self.chunk_embedding_matrix.weight, mean=0.0, std=0.1)
        for w in self.ws:
            nn.init.normal_(w, mean=0.0, std=w_init_std)

    def forward(self, preference: torch.Tensor) -> dict[str, torch.Tensor]:
        """Generate the target weights for a given preference ray.

        Args:
            preference: Preference ray, shape ``(preference_dim,)``.

        Returns:
            Dictionary mapping each parameter name to its generated tensor.
        """
        # preference: (preference_dim,) -> weighted sum of per-objective embeddings
        pref_emb = preference @ self.preference_embedding_matrix.weight  # (pref_emb_dim,)
        chunk_emb = self.chunk_embedding_matrix.weight  # (C, chunk_emb_dim)
        inp = torch.cat([pref_emb.unsqueeze(0).expand(self.num_chunks, -1), chunk_emb], dim=1)
        rep = self.fc(inp)  # (C, hidden)
        # (C, num_ws * w_dim)
        flat = torch.cat([F.linear(rep, w) for w in self.ws], dim=1).reshape(-1)

        out, pos = {}, 0
        for name, shape in self.layer_to_shape.items():
            n = shape.numel()
            out[name] = flat[pos : pos + n].reshape(shape)
            pos += n
        return out


def generate_weights(
    hnet: ResnetHyper, ray: torch.Tensor, base: dict[str, torch.Tensor] | None
) -> dict[str, torch.Tensor]:
    """Generate the weights of the target network for a preference ray.

    Args:
        hnet: The hypernetwork.
        ray: Preference ray ``[w_retain, w_forget]``.
        base: Weights of the pretrained model; if given the hypernetwork output is added to them.

    Returns:
        Dictionary mapping each parameter name to its tensor.
    """
    w = hnet(ray)
    if base is not None:  # theta = theta_pretrained + hnet(ray)
        w = {k: base[k] + v for k, v in w.items()}
    return w
