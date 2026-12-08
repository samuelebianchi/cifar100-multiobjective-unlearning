"""Evaluation of the hypernetwork: accuracy and objectives of the models of a set of rays."""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from unlearning.losses import forget_loss, retain_loss
from unlearning.models import ResnetHyper, forward_with_weights, generate_weights

logger = logging.getLogger(__name__)


def log_eval(tag: str, split: str, res: dict[str, list]) -> None:
    """Log an evaluation in two readable lines: the first ray (lowest w_forget), the last one.

    With the default evaluation rays these are the extremes (1, 0) and (0, 1).

    'loss' is the training objective of each subset (retain loss / forget loss), evaluated on
    the samples of the retained classes / of the forgotten class(es).

    Args:
        tag: Prefix of the log lines (e.g. the epoch).
        split: Name of the evaluated split (``"val"``, ``"test"`` or ``"train"``).
        res: Result dictionary returned by `evaluate`.
    """
    for i, name in ((0, "ray favouring RETAIN"), (-1, "ray favouring FORGET")):
        w = res["ray"][i]
        logger.info(
            f"{tag} | {split} set | {name} (weight retain={w[0]:.2f}, forget={w[1]:.2f}) | "
            f"retained classes: accuracy {res['retain_acc'][i]:.3f}, "
            f"loss {res['retain_loss'][i]:.4f} | "
            f"forgotten class: accuracy {res['forget_acc'][i]:.3f}, "
            f"loss {res['forget_loss'][i]:.4f}"
        )


@torch.no_grad()
def evaluate(
    hnet: ResnetHyper,
    net: nn.Module,
    loader: DataLoader,
    rays: np.ndarray,
    device: torch.device,
    forget_classes: Sequence[int],
    base: dict[str, torch.Tensor] | None = None,
    loss_kinds: tuple[str, str] = ("ce", "uniform"),
    forget_ce_cap: float | None = None,
) -> dict[str, list]:
    """Evaluate the hypernetwork on a set of rays, using MIXED batches.

    For each ray it computes the accuracy and the training objective, separately for the samples
    of the retained classes and for those of the forgotten class(es). The objective is the one
    used in training: the retain loss (``--retain-loss``) on the retained-class samples and the
    forget loss (``--forget-loss``) on the forgotten-class samples, averaged over the samples.

    Args:
        hnet: The hypernetwork.
        net: The target network (torchvision ResNet18), called with the generated weights.
        loader: Sequential loader over the evaluation set.
        rays: Preference rays ``[w_retain, w_forget]``, shape ``(n_rays, 2)``.
        device: Device where the evaluation runs.
        forget_classes: Labels of the forgotten classes.
        base: Weights of the pretrained model or None.
        loss_kinds: ``(retain_kind, forget_kind)`` of the training objectives.
        forget_ce_cap: Cap of the cross-entropy of the ``neg_ce`` forget objective (or None).

    Returns:
        Dictionary of lists (one entry per ray) with keys ``ray``, ``retain_acc``,
        ``forget_acc``, ``retain_loss`` and ``forget_loss``.
    """
    retain_kind, forget_kind = loss_kinds
    hnet.eval()
    forget_labels = torch.tensor(forget_classes, device=device)
    results = defaultdict(list)
    base_logits_cache = []  # theta_0 logits of each batch: same for every ray, computed once
    for ray in rays:
        ray_tensor = torch.from_numpy(ray.astype(np.float32)).to(device)
        ray_tensor = ray_tensor / ray_tensor.sum()
        weights = generate_weights(hnet, ray_tensor, base)  # one generation per ray

        subsets = ("retain", "forget")
        num_samples = dict.fromkeys(subsets, 0)
        num_correct = dict.fromkeys(subsets, 0)
        loss_sum = dict.fromkeys(subsets, 0.0)
        for batch_idx, (images, labels) in enumerate(loader):
            images, labels = images.to(device), labels.to(device)
            logits = forward_with_weights(net, images, weights)
            base_logits = None
            if retain_kind == "kl":
                if len(base_logits_cache) <= batch_idx:
                    base_logits_cache.append(forward_with_weights(net, images, base))
                base_logits = base_logits_cache[batch_idx]
            is_forgotten = torch.isin(labels, forget_labels)
            is_correct = logits.argmax(dim=1).eq(labels)
            loss_per_sample = {
                "retain": retain_loss(logits, labels, retain_kind, base_logits),
                "forget": forget_loss(logits, labels, forget_kind, forget_labels, forget_ce_cap),
            }
            for subset, in_subset in (("retain", ~is_forgotten), ("forget", is_forgotten)):
                num_samples[subset] += in_subset.sum().item()
                num_correct[subset] += is_correct[in_subset].sum().item()
                loss_sum[subset] += loss_per_sample[subset][in_subset].sum().item()

        results["ray"].append(ray_tensor.cpu().tolist())
        for subset in subsets:
            n = max(num_samples[subset], 1)
            results[f"{subset}_acc"].append(num_correct[subset] / n)
            results[f"{subset}_loss"].append(loss_sum[subset] / n)
    return results
