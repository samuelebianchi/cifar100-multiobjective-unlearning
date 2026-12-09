"""Hypernetwork that maps a preference ray to the weights of the target ResNet18.

Adapted from the ResNet hypernetwork of the original implementation (Navon et al., ICLR 2021,
https://github.com/AvivNavon/pareto-hypernetworks, MIT license).
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


class ResnetHyper(nn.Module):
    """Hypernetwork that maps a preference ray to the weights of the target ResNet18."""

    def __init__(
        self,
        layer_to_shape: dict[str, torch.Size],
        preference_dim: int = 2,
        preference_embedding_dim: int = 32,
        hidden_dim: int = 100,
        chunk_embedding_dim: int = 64,
        num_ws: int = 11,
        w_dim: int = 10000,
        w_init_std: float = 0.1,
    ) -> None:
        """Initialise the hypernetwork.

        Args:
            layer_to_shape: Name and shape of every parameter of the target network.
            preference_dim: Number of objectives (here 2: retain and forget).
            preference_embedding_dim: Size of the preference embedding.
            hidden_dim: Width of the hidden layers of the MLP.
            chunk_embedding_dim: Size of the chunk embedding.
            num_ws: Number of W matrices.
            w_dim: Number of weights that each W matrix generates per chunk.
            w_init_std: Standard deviation of the W initialisation.
        """
        super().__init__()
        self.layer_to_shape = layer_to_shape

        # Computing the number of chunks necessary to cover all the target parameters
        # Each chunk generates num_ws * w_dim weights
        n_target = sum(shape.numel() for shape in layer_to_shape.values())
        self.num_chunks = math.ceil(n_target / (num_ws * w_dim))

        self.chunk_embedding_matrix = nn.Embedding(self.num_chunks, chunk_embedding_dim)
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
            preference: Preference ray, shape (preference_dim,).

        Returns:
            Dictionary mapping each parameter name to its generated tensor.
        """
        # Preference embedding: weighted sum of the per-objective embeddings
        pref_emb = preference @ self.preference_embedding_matrix.weight  # (pref_emb_dim,)
        pref_emb = pref_emb.repeat(self.num_chunks, 1)  # create yone copy of the embedding for each chunk
        chunk_emb = self.chunk_embedding_matrix.weight  # (num_chunks, chunk_emb_dim)

        mlp_input = torch.cat([pref_emb, chunk_emb], dim=1)
        features = self.fc(mlp_input)  # (num_chunks, hidden_dim)

        # Each W matrix turns the features of every chunk into w_dim weights
        outputs = []
        for w in self.ws:
            outputs.append(F.linear(features, w))  # (num_chunks, w_dim)
        flat_weights = torch.cat(outputs, dim=1).reshape(-1)

        # Cut the flat vector into one tensor for each parameter of the target network
        weights = {}
        start = 0
        for name, shape in self.layer_to_shape.items():
            end = start + shape.numel()
            weights[name] = flat_weights[start:end].reshape(shape)
            start = end
        return weights


def generate_weights(
    hnet: ResnetHyper, ray: torch.Tensor, base: dict[str, torch.Tensor] | None
) -> dict[str, torch.Tensor]:
    """Generate the weights of the target network for a preference ray.

    Args:
        hnet: The hypernetwork.
        ray: Preference ray [w_retain, w_forget].
        base: Weights of the pretrained model. If given, they are added to the
            hypernetwork output, so the hypernetwork only learns the change.

    Returns:
        Dictionary mapping each parameter name to its tensor.
    """
    weights = hnet(ray)
    if base is not None:
        for name in weights:
            weights[name] = base[name] + weights[name]
    return weights