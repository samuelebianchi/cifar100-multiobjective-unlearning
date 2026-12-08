"""Training loop of the Pareto HyperNetwork for class unlearning (CIFAR-100, ResNet18).

Objectives (preference ray = [w_retain, w_forget]):
  f_retain : cross-entropy ('ce') or KL from the original model ('kl') on retain samples
  f_forget : 'uniform' = KL(U_S || softmax), >= 0 (recommended, paper eq. 2), with U_S the
                         uniform distribution over the surviving classes only
             'neg_ce'  = -CE, i.e. gradient ascent: unbounded, negative, NOT usable with EPO;
                         with --forget-ce-cap c it becomes -min(CE, c): same gradient as the
                         ascent until CE reaches c, zero beyond, so the objective is bounded

The losses are in `unlearning.losses`; the command line is in ``scripts/train_phn.py``.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from tqdm import trange

from unlearning.constants import HN_NUM_WS, NUM_CLASSES
from unlearning.data import UnlearningData, cycle
from unlearning.evaluation import evaluate, log_eval
from unlearning.losses import forget_loss, retain_loss
from unlearning.models import (
    ResnetHyper,
    build_reference_resnet18,
    forward_with_weights,
    generate_weights,
    get_layer_to_shape,
)
from unlearning.solvers import EPOSolver, LinearScalarizationSolver
from unlearning.utils import build_eval_rays, count_parameters, get_device, sample_ray

logger = logging.getLogger(__name__)


def train(args: argparse.Namespace) -> None:
    """Train the hypernetwork and periodically evaluate it.

    Results are written to ``<out_dir>/results.json``, the training objectives of every epoch to
    ``<out_dir>/train_log.json`` and the hypernetwork to ``<out_dir>/hnet.pt`` after each
    evaluation.

    Args:
        args: Parsed command-line arguments, see `get_args`.

    Raises:
        ValueError: If ``--retain-loss kl`` is used without ``--base-ckpt``.
    """
    if args.retain_loss == "kl" and not args.base_ckpt:
        raise ValueError("--retain-loss kl needs --base-ckpt (theta_0 is the anchor)")
    if args.forget_ce_cap is not None and args.forget_loss != "neg_ce":
        raise ValueError("--forget-ce-cap only applies to --forget-loss neg_ce")
    if args.full_retain and args.retain_ratio is not None:
        raise ValueError("--full-retain and --retain-ratio are mutually exclusive")
    if args.retain_ratio is not None and args.retain_ratio <= 0:
        raise ValueError("--retain-ratio must be > 0")
    if args.delta_l2 < 0:
        raise ValueError("--delta-l2 must be >= 0")
    if args.delta_l2 > 0 and not args.base_ckpt:
        raise ValueError("--delta-l2 needs --base-ckpt")
    device = get_device(no_cuda=args.no_cuda, gpus=args.gpus)

    # ---- nets
    layer_to_shape = get_layer_to_shape(NUM_CLASSES)
    hnet = ResnetHyper(
        layer_to_shape,
        hidden_dim=args.ray_hidden,
        num_ws=HN_NUM_WS[args.hn_size],
        w_dim=args.w_dim,
        w_init_std=args.w_init_std,
    ).to(device)
    # target: the torchvision ResNet18 itself. Its own parameters are never used (the generated
    # weights replace them at every call, see `forward_with_weights`), only its buffers are.
    net = build_reference_resnet18(NUM_CLASSES).to(device)
    net.requires_grad_(False)
    n_target = sum(s.numel() for s in layer_to_shape.values())
    logger.info(
        f"target params: {n_target:,} | HN params: {count_parameters(hnet):,} "
        f"| chunks: {hnet.num_chunks}"
    )

    base = None
    if args.base_ckpt:
        net.load_state_dict(torch.load(args.base_ckpt, map_location=device, weights_only=True))
        base = {n: p.detach().clone() for n, p in net.named_parameters()}
        # eval mode: BatchNorm uses the frozen statistics of the pretrained model, both in
        # training and in evaluation
        net.eval()
        logger.info(f"delta mode: base weights + frozen BN stats from {args.base_ckpt}")
    else:
        # BatchNorm uses batch statistics (as in the original code): always evaluate on
        # *mixed* batches (all classes), never on forget-only batches
        net.train()

    # ---- data
    data = UnlearningData(
        args.data_root,
        args.forget_classes,
        args.retain_bs,
        args.forget_bs,
        num_workers=args.num_workers,
        retain_ratio=None if args.full_retain else (args.retain_ratio or 1.0),
        seed=args.seed,
    )
    logger.info(
        f"retain: {len(data.retain_set)} | forget: {len(data.forget_set)} "
        f"(classes {data.forget_classes})"
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "data_info.json").open("w") as f:
        json.dump(
            {
                "forget_classes": data.forget_classes,
                "retain_size": len(data.retain_set),
                "forget_size": len(data.forget_set),
                "effective_retain_ratio": len(data.retain_set) / len(data.forget_set),
            },
            f,
        )
    forget_iter = cycle(data.forget_loader)
    forget_classes = torch.tensor(data.forget_classes, device=device)

    # ---- optimisation
    optimizer = torch.optim.Adam(hnet.parameters(), lr=args.lr, weight_decay=args.wd)
    if args.solver == "epo":
        solver = EPOSolver(n_tasks=2, n_params=count_parameters(hnet))
    else:
        solver = LinearScalarizationSolver(n_tasks=2)

    # evaluation rays [w_retain, w_forget], ordered by increasing w_forget
    test_rays = build_eval_rays(args.n_rays)
    results = {}

    # evaluation of the starting point (before any training), same pipeline as later epochs
    loss_kinds = (args.retain_loss, args.forget_loss)
    t0 = evaluate(
        hnet,
        net,
        data.val_loader,
        test_rays,
        device,
        data.forget_classes,
        base,
        loss_kinds,
        args.forget_ce_cap,
    )
    results["epoch_0"] = {"val": t0}
    log_eval("epoch 0 (initial model)", "val", t0)

    # mean training objectives of each epoch (over the steps, each with a different random ray)
    train_log = {"retain_loss": [], "forget_loss": [], "delta_sq_norm": []}
    pbar = trange(args.n_epochs)
    for epoch in pbar:
        hnet.train()
        objective_sums = np.zeros(2)
        delta_sq_sum = 0.0
        for xr, yr in data.retain_loader:
            xf, yf = next(forget_iter)
            xr, yr, xf, yf = xr.to(device), yr.to(device), xf.to(device), yf.to(device)
            nr = len(xr)

            optimizer.zero_grad()
            ray = sample_ray(args.alpha, device)
            weights = generate_weights(hnet, ray, base)
            # one forward on the concatenated batch -> BN statistics are shared
            # between retain and forget samples (consistent with mixed-batch eval)
            logits = forward_with_weights(net, torch.cat([xr, xf]), weights)
            base_logits = None
            if args.retain_loss == "kl":
                with torch.no_grad():  # theta_0 on the same retain batch (frozen BN stats)
                    base_logits = forward_with_weights(net, xr, base)
            l_retain = retain_loss(logits[:nr], yr, args.retain_loss, base_logits).mean()
            l_forget = forget_loss(
                logits[nr:], yf, args.forget_loss, forget_classes, args.forget_ce_cap
            ).mean()
            losses = torch.stack((l_retain, l_forget))  # reported objectives (no penalty)
            if base is not None:
                delta_sq = sum(((weights[k] - base[k]) ** 2).sum() for k in weights)
                delta_sq_sum += float(delta_sq.detach())
            # objectives given to the solver: the offset penalty is part of the retain one
            solver_losses = losses
            if args.delta_l2 > 0:
                solver_losses = torch.stack((l_retain + args.delta_l2 * delta_sq, l_forget))

            loss = solver(solver_losses, ray, list(hnet.parameters()))
            loss.backward()
            optimizer.step()
            objective_sums += losses.detach().cpu().numpy()

        # mean over the steps of the epoch (one step per batch of the retain loader)
        objective_sums /= len(data.retain_loader)
        train_log["retain_loss"].append(float(objective_sums[0]))
        train_log["forget_loss"].append(float(objective_sums[1]))
        train_log["delta_sq_norm"].append(delta_sq_sum / len(data.retain_loader))
        desc = f"train loss | retain set {objective_sums[0]:.4f} | forget set {objective_sums[1]:.4f}"
        if base is not None:
            desc += f" | |delta|^2 {train_log['delta_sq_norm'][-1]:.1f}"
        pbar.set_description(desc)

        if (epoch + 1) % args.eval_every == 0 or epoch == args.n_epochs - 1:
            entry = {
                "val": evaluate(
                    hnet,
                    net,
                    data.val_loader,
                    test_rays,
                    device,
                    data.forget_classes,
                    base,
                    loss_kinds,
                    args.forget_ce_cap,
                )
            }
            if not args.no_train_eval:
                entry["train"] = evaluate(
                    hnet,
                    net,
                    data.train_eval_loader,
                    test_rays,
                    device,
                    data.forget_classes,
                    base,
                    loss_kinds,
                    args.forget_ce_cap,
                )
            if epoch == args.n_epochs - 1:
                # the test set is used only once, on the final model
                entry["test"] = evaluate(
                    hnet,
                    net,
                    data.test_loader,
                    test_rays,
                    device,
                    data.forget_classes,
                    base,
                    loss_kinds,
                    args.forget_ce_cap,
                )
            results[f"epoch_{epoch + 1}"] = entry
            for split in ("val", "test", "train"):
                if split in entry:
                    log_eval(f"epoch {epoch + 1}", split, entry[split])
            with (out_dir / "results.json").open("w") as f:
                json.dump(results, f)
            with (out_dir / "train_log.json").open("w") as f:
                json.dump(train_log, f)
            torch.save({"hnet": hnet.state_dict(), "args": vars(args)}, out_dir / "hnet.pt")
