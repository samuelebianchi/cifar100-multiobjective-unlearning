"""Objectives of the unlearning problem: retain and forget losses."""

import torch
import torch.nn.functional as F


def retain_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    kind: str,
    base_logits: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the loss on the samples to retain.

    Args:
        logits: Outputs of the model being trained, shape (B, C).
        y: True labels, shape (B,) (used only by "ce").
        kind: Type of loss to compute
            - "kl": KL divergence between the original and current model distributions, KL(p_base || p_theta).
            - "ce": cross-entropy between the model predictions and the real labels.
        base_logits: Outputs of the original model on the same samples, shape (B, C) (used only by "kl").

    Returns:
        Loss of each sample, shape ``(B,)``

    Raises:
        ValueError: If kind is not "kl" or "ce".
    """
    if kind == "kl":
        log_probs = F.log_softmax(logits, dim=1)
        base_probs = F.softmax(base_logits, dim=1)
        kl_per_class = F.kl_div(log_probs, base_probs, reduction="none")  # shape (B, C)
        return kl_per_class.sum(dim=1)
    elif kind == "ce":
        return F.cross_entropy(logits, y, reduction="none")
    else:
        raise ValueError(f"unknown retain loss: {kind}")


def forget_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    kind: str,
    forget_classes: torch.Tensor,
) -> torch.Tensor:
    """Compute the loss on the samples to forget.

    Args:
        logits: Outputs of the model being trained, shape (B, C).
        y: True labels, shape (B,) (used only by "neg_ce")
        kind: Type of loss to compute
            - "uniform": KL divergence toward a uniform distribution:
               KL(U_S || p_theta), where U_S is uniform over the classes to be retained; 
            - "neg_ce": negative cross-entropy (gradient ascent).
        forget_classes: Labels of the forgotten classes, shape (k,) (used only by "uniform").

    Returns:
        Loss of each sample, shape ``(B,)``

    Raises:
        ValueError: If kind is not "uniform" or "neg_ce".
    """
    if kind == "uniform":
        log_probs = F.log_softmax(logits, dim=1)

        # Building the uniform distribution across the classes to be retained
        # Create a target vector as long as the number of classes, with all elements initialized to 1
        target = torch.ones(logits.size(1), device=logits.device)
        # Set the target probability for the classes to be forgotten to 0
        target[forget_classes] = 0.0
        # Normalize the vector so that its sum is 1
        target = target / target.sum()

        target = target.expand_as(log_probs)  # replicate this ideal distribution for each element in the batch.
        # KL divergence between the model prediction and the uniform distribution:
        # computed for each class, then summed over the classes of each sample
        kl_per_class = F.kl_div(log_probs, target, reduction="none")  # shape (B, C)
        return kl_per_class.sum(dim=1)  # shape (B,)
    elif kind == "neg_ce":
        # The solver minimizes the loss, but we want to maximize the error, so we have to flip the sign
        return -F.cross_entropy(logits, y, reduction="none")
    else:
        raise ValueError(f"unknown forget loss: {kind}")