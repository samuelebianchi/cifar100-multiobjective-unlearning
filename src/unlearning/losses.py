"""Retain and forget objectives of the unlearning problem."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def retain_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    kind: str,
    base_logits: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-sample retain objective, to be minimised.

    Args:
        logits: Model outputs, shape ``(B, C)``.
        y: True labels, shape ``(B,)`` (used only by ``ce``).
        kind: ``"kl"`` for KL(p_theta0 || p_theta), ``"ce"`` for the cross-entropy.
        base_logits: Outputs of the original model theta_0 on the same samples (``kl`` only).

    Returns:
        Loss of each sample, shape ``(B,)``; the batch loss is its mean.
    """
    if kind not in ("kl", "ce"):
        raise ValueError(f"unknown retain loss kind: {kind!r}")
    if kind == "kl":  # KL(p_theta0 || p_theta) on retain samples (eq. 3 of the EMOO-MU paper)
        return F.kl_div(
            F.log_softmax(logits, dim=1), F.softmax(base_logits, dim=1), reduction="none"
        ).sum(dim=1)
    return F.cross_entropy(logits, y, reduction="none")


def forget_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    kind: str,
    forget_classes: torch.Tensor,
    ce_cap: float | None = None,
) -> torch.Tensor:
    """Per-sample forget objective, to be minimised.

    Args:
        logits: Model outputs, shape ``(B, C)``.
        y: True labels, shape ``(B,)`` (used only by ``neg_ce``).
        kind: ``"uniform"`` for KL(U_S || p_theta), ``"neg_ce"`` for ``-CE``. U_S is the
            uniform distribution over the surviving classes S (all the classes except the
            forgotten ones) and p_theta the softmax over all the classes. It equals
            ``-mean_{c in S} log p_theta(c) - log |S|``: it is >= 0 and goes to zero when the
            probability is spread uniformly over S and no mass is left on the forgotten classes.
        forget_classes: Labels of the forgotten classes, shape ``(k,)`` (``uniform`` only).
        ce_cap: Only for ``neg_ce``: the cross-entropy is clamped at this value, so the loss is
            ``-min(CE, ce_cap)``. If None the ascent is unbounded.

    Returns:
        Loss of each sample, shape ``(B,)``; the batch loss is its mean. ``neg_ce`` is negative
        and unbounded below unless ``ce_cap`` is set.
    """
    if kind == "uniform":
        # U_S: uniform over the surviving classes, 0 on the forgotten ones (kl_div gives 0 there)
        target = torch.ones(logits.size(1), device=logits.device)
        target[forget_classes] = 0.0
        target = (target / target.sum()).expand_as(logits)
        return F.kl_div(F.log_softmax(logits, dim=1), target, reduction="none").sum(dim=1)
    if kind != "neg_ce":
        raise ValueError(f"unknown forget loss kind: {kind!r}")
    # 'neg_ce': gradient ascent on the forget set. The solver MINIMISES the loss, so the sign
    # must be negative (a plain +CE would make the model learn the forget class).
    ce = F.cross_entropy(logits, y, reduction="none")
    if ce_cap is not None:  # beyond the cap the gradient is zero: the objective is bounded
        ce = ce.clamp(max=ce_cap)
    return -ce
