"""Evaluation of the hypernetwork: accuracy and losses of the models of a set of rays."""

import logging
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from unlearning.losses import forget_loss, retain_loss
from unlearning.models import ResnetHyper, forward_with_weights, generate_weights

logger = logging.getLogger(__name__)


def log_eval(tag: str, split: str, res: dict[str, list]) -> None:
    """Log an evaluation on two lines: the first ray and the last one.

    The first ray has the lowest w_forget and the last one the highest. With the default
    evaluation rays these are the extremes (1, 0) and (0, 1).

    Args:
        tag: Prefix of the log lines (e.g. the epoch).
        split: Name of the evaluated split ("val", "test" or "train").
        res: Result dictionary returned by `evaluate`.
    """
    for idx, name in ((0, "ray favouring RETAIN"), (len(res["ray"]) - 1, "ray favouring FORGET")):
        w = res["ray"][idx]
        logger.info(
            f"{tag} | {split} set | {name} (weight retain={w[0]:.2f}, forget={w[1]:.2f}) | "
            f"retained classes: accuracy {res['retain_acc'][idx]:.3f}, "
            f"loss {res['retain_loss'][idx]:.4f} | "
            f"forgotten class: accuracy {res['forget_acc'][idx]:.3f}, "
            f"loss {res['forget_loss'][idx]:.4f}"
        )


@torch.no_grad()
def evaluate(
    hnet: ResnetHyper,
    net: nn.Module,
    loader: DataLoader,
    rays: np.ndarray,
    device: torch.device,
    forget_classes: Sequence[int],
    base: dict[str, torch.Tensor],
    loss_kinds: tuple[str, str] = ("ce", "uniform"),
) -> dict[str, list]:
    """Evaluate the hypernetwork on a set of rays, using batches with all the classes.

    For each ray it computes accuracy and loss, separately on the samples of the retained
    classes and on those of the forgotten classes. The losses are the same used in training, 
    averaged over the samples.

    Args:
        hnet: The hypernetwork.
        net: The target network (torchvision ResNet18), called with the generated weights.
        loader: Sequential loader over the evaluation set.
        rays: Preference rays [w_retain, w_forget], shape (n_rays, 2).
        device: Device where the evaluation runs.
        forget_classes: Labels of the forgotten classes.
        base: Weights of the pretrained model, added to the hypernetwork output.
        loss_kinds: (retain_kind, forget_kind) of the training losses.

    Returns:
        Dictionary of lists (one entry per ray) with keys "ray", "retain_acc", "forget_acc",
        "retain_loss" and "forget_loss".
    """
    retain_kind, forget_kind = loss_kinds
    hnet.eval()
    forget_class_tensor = torch.tensor(forget_classes, device=device)

    # Outputs of theta_0 on every batch: they do not depend on the ray, so they are computed
    # once here and reused for all the rays
    base_logits_per_batch = []
    if retain_kind == "kl":
        for images, _ in loader:
            base_logits_per_batch.append(forward_with_weights(net, images.to(device), base))

    results = {
        "ray": [],
        "retain_acc": [],
        "forget_acc": [],
        "retain_loss": [],
        "forget_loss": [],
    }

    for ray in rays:
        # The rays on the circle have norm 1: rescale them to sum 1, as the training rays
        ray_tensor = torch.from_numpy(ray.astype(np.float32)).to(device)
        ray_tensor = ray_tensor / ray_tensor.sum()
        weights = generate_weights(hnet, ray_tensor, base) 

        n_retain = 0
        n_forget = 0
        correct_retain = 0
        correct_forget = 0
        loss_retain_sum = 0.0
        loss_forget_sum = 0.0

        for batch_idx, (images, labels) in enumerate(loader):
            images, labels = images.to(device), labels.to(device)

            # The forward pass uses the whole batch (retain and forget samples together)
            logits = forward_with_weights(net, images, weights)
            is_correct = logits.argmax(dim=1) == labels

            # Boolean masks that split the batch in two groups, e.g. with forgotten class 57:
            # labels = [3, 57, 12, 57] -> is_forget = [F, T, F, T], is_retain = [T, F, T, F]
            is_forget = torch.isin(labels, forget_class_tensor)
            is_retain = ~is_forget

            base_logits = None
            if retain_kind == "kl":
                base_logits = base_logits_per_batch[batch_idx]

            # Loss of each sample, then only the samples of each group are summed
            retain_losses = retain_loss(logits, labels, retain_kind, base_logits)
            forget_losses = forget_loss(logits, labels, forget_kind, forget_class_tensor)

            # x[mask] keeps only the entries where the mask is True (and True counts as 1 in a sum)

            # Total number of samples of the retained classes seen so far (adding this batch)
            n_retain += is_retain.sum().item()
            # Total number of those samples classified correctly so far
            correct_retain += is_correct[is_retain].sum().item()
            # Sum of the losses of those samples so far
            loss_retain_sum += retain_losses[is_retain].sum().item()

            # Total number of samples of the forgotten classes seen so far (adding this batch)
            n_forget += is_forget.sum().item()
            # Total number of those samples classified correctly so far
            correct_forget += is_correct[is_forget].sum().item()
            # Sum of the losses of those samples so far
            loss_forget_sum += forget_losses[is_forget].sum().item()

        # Save the ray used for this evaluation
        results["ray"].append(ray_tensor.cpu().tolist())
        # Accuracy on the retained classes = correct samples / total samples
        results["retain_acc"].append(correct_retain / n_retain)
        # Accuracy on the forgotten classes = correct samples / total samples
        results["forget_acc"].append(correct_forget / n_forget)
        # Mean loss on the retained classes = sum of the losses / total samples
        results["retain_loss"].append(loss_retain_sum / n_retain)
        # Mean loss on the forgotten classes = sum of the losses / total samples
        results["forget_loss"].append(loss_forget_sum / n_forget)

    return results