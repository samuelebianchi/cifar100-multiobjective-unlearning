"""Training loop of the Pareto HyperNetwork for class unlearning (CIFAR-100, ResNet18).

The two objectives are weighted by a preference ray [w_retain, w_forget]:
  retain loss: "ce" (cross-entropy) or "kl" (KL from the original model), on retain samples.
  forget loss: "uniform" (KL from the uniform distribution over the classes not forgotten)
               or "neg_ce" (negative cross-entropy: unbounded, not usable with EPO).

The losses are in `unlearning.losses`
"""

import argparse
import json
import logging
from pathlib import Path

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
    """Train the hypernetwork and evaluate it periodically.

    The function writes the following files in args.out_dir:
    - data_info.json (sizes of the sets).
    - results.json (all the evaluations).
    - train_log.json (mean training losses of every epoch).
    - hnet.pt (the hypernetwork, saved after each evaluation),

    Args:
        args: Command-line arguments, see scripts/train_phn.py.

    Raises:
        ValueError: If the combination of arguments is not valid.
    """
    # Checking the arguments
    if args.retain_loss == "kl" and not args.base_ckpt:
        raise ValueError("--retain-loss kl needs --base-ckpt (theta_0 is the anchor)")
    if args.full_retain and args.retain_ratio is not None:
        raise ValueError("--full-retain and --retain-ratio are mutually exclusive")
    if args.delta_l2 < 0:
        raise ValueError("--delta-l2 must be >= 0")
    if args.delta_l2 > 0 and not args.base_ckpt:
        raise ValueError("--delta-l2 needs --base-ckpt")

    device = get_device(no_cuda=args.no_cuda, gpus=args.gpus)

    # Building the Hypernetwork
    layer_to_shape = get_layer_to_shape(NUM_CLASSES)
    hnet = ResnetHyper(
        layer_to_shape,
        hidden_dim=args.ray_hidden,
        num_ws=HN_NUM_WS[args.hn_size],
        w_dim=args.w_dim,
        w_init_std=args.w_init_std,
    ).to(device)

    # Building the Target Network (ResNet18)
    # The target network gives the architecture and the BatchNorm buffers: its own weights
    # are replaced by the generated ones at every forward pass
    net = build_reference_resnet18(NUM_CLASSES).to(device)
    net.requires_grad_(False)

    n_target = sum(shape.numel() for shape in layer_to_shape.values())
    logger.info(
        f"target params: {n_target:,} | HN params: {count_parameters(hnet):,} "
        f"| chunks: {hnet.num_chunks}"
    )

    # Initializing the target network with the pretrained model theta_0 (optional)
    base = None
    if args.base_ckpt:
        net.load_state_dict(torch.load(args.base_ckpt, map_location=device, weights_only=True))
        base = {}
        for name, param in net.named_parameters():
            base[name] = param.detach().clone()
        # BatchNorm uses the frozen statistics of the pretrained model, in training and evaluation
        net.eval()
        logger.info(f"delta mode: base weights + frozen BN stats from {args.base_ckpt}")
    else:
        # BatchNorm uses the batch statistics: evaluate only on batches with all the classes
        net.train()

    
    if args.full_retain:
        retain_ratio = None # None means all the retained-class images are used for training
    elif args.retain_ratio is not None:
        retain_ratio = args.retain_ratio
    else:
        retain_ratio = 1.0

    # Load the CIFAR-100 dataset and build the train/val/test split, for more details see `unlearning/data/cifar100.py`
    data = UnlearningData(
        args.data_root,
        args.forget_classes,
        args.retain_bs,
        args.forget_bs,
        num_workers=args.num_workers,
        retain_ratio=retain_ratio,
        seed=args.seed,
    )
    logger.info(
        f"retain: {len(data.retain_set)} | forget: {len(data.forget_set)} "
        f"(classes {data.forget_classes})"
    )

    # Writing data information into data_info.json
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_info = {
        "forget_classes": data.forget_classes,
        "retain_size": len(data.retain_set),
        "forget_size": len(data.forget_set),
        "effective_retain_ratio": len(data.retain_set) / len(data.forget_set),
    }
    with (out_dir / "data_info.json").open("w") as f:
        json.dump(data_info, f)

    forget_iter = cycle(data.forget_loader)  # the forget set is small: loop over it endlessly
    forget_classes = torch.tensor(data.forget_classes, device=device)

    # Optimizer and solver
    hnet_params = list(hnet.parameters())
    optimizer = torch.optim.Adam(hnet_params, lr=args.lr, weight_decay=args.wd)
    if args.solver == "epo":
        solver = EPOSolver(n_tasks=2, n_params=count_parameters(hnet))
    else:
        solver = LinearScalarizationSolver(n_tasks=2)

    # Evaluation of the initial model on the evluation rays
    test_rays = build_eval_rays(args.n_rays)
    loss_kinds = (args.retain_loss, args.forget_loss)
    results = {}
    results["epoch_0"] = {
        "val": evaluate(
            hnet, net, data.val_loader, test_rays, device, data.forget_classes, base, loss_kinds
        )
    }
    log_eval("epoch 0 (initial model)", "val", results["epoch_0"]["val"])

    # Training the hypernetwork
    train_log = {"retain_loss": [], "forget_loss": [], "delta_sq_norm": []}
    pbar = trange(args.n_epochs)
    for epoch in pbar:
        hnet.train()
        retain_sum = 0.0
        forget_sum = 0.0
        delta_sq_sum = 0.0

        for xr, yr in data.retain_loader:
            xf, yf = next(forget_iter)
            xr, yr = xr.to(device), yr.to(device)
            xf, yf = xf.to(device), yf.to(device)
            n_retain = len(xr)

            optimizer.zero_grad()

            # Sampling a random ray and then generating the weights of the target network
            ray = sample_ray(args.alpha, device)
            weights = generate_weights(hnet, ray, base)

            # One forward pass on retain + forget samples together, so that BatchNorm
            # statistics are shared (as in the evaluation)
            logits = forward_with_weights(net, torch.cat([xr, xf]), weights)

            # If we want to use KL as retain loss we have to compute the outputs of the model 
            # theta_0 on the same retain batch by calling `forward_with_weights` on the base model.
            base_logits = None
            if args.retain_loss == "kl":
                with torch.no_grad():
                    base_logits = forward_with_weights(net, xr, base)

            # Computing the losses (retain and forget)
            l_retain = retain_loss(logits[:n_retain], yr, args.retain_loss, base_logits).mean()
            l_forget = forget_loss(logits[n_retain:], yf, args.forget_loss, forget_classes).mean()

            # Squared distance between the generated weights and theta_0
            if base is not None:
                delta_sq = 0
                for name in weights:
                    delta_sq = delta_sq + ((weights[name] - base[name]) ** 2).sum()
                delta_sq_sum += delta_sq.item()

            # If delta_l2 > 0 the L2 penalty is added to the retain objective given to the solver,
            # but the logged losses do not include it
            solver_retain = l_retain
            if args.delta_l2 > 0:
                solver_retain = l_retain + args.delta_l2 * delta_sq
            solver_losses = torch.stack((solver_retain, l_forget))

            loss = solver(solver_losses, ray, hnet_params)
            loss.backward()
            optimizer.step()

            retain_sum += l_retain.item()
            forget_sum += l_forget.item()

        # Mean of the losses over the steps of the epoch
        n_steps = len(data.retain_loader)
        mean_retain = retain_sum / n_steps
        mean_forget = forget_sum / n_steps
        mean_delta_sq = delta_sq_sum / n_steps
        train_log["retain_loss"].append(mean_retain)
        train_log["forget_loss"].append(mean_forget)
        train_log["delta_sq_norm"].append(mean_delta_sq)

        desc = f"train loss | retain set {mean_retain:.4f} | forget set {mean_forget:.4f}"
        if base is not None:
            desc += f" | |delta|^2 {mean_delta_sq:.1f}"
        pbar.set_description(desc)

        # Periodic evaluation
        is_last_epoch = epoch == args.n_epochs - 1
        if (epoch + 1) % args.eval_every == 0 or is_last_epoch:
            loaders = {"val": data.val_loader}
            if not args.no_train_eval:
                loaders["train"] = data.train_eval_loader
            if is_last_epoch:
                loaders["test"] = data.test_loader  # the test set is used only on the final model

            entry = {}
            for split, loader in loaders.items():
                entry[split] = evaluate(
                    hnet, net, loader, test_rays, device, data.forget_classes, base, loss_kinds
                )
                log_eval(f"epoch {epoch + 1}", split, entry[split])
            results[f"epoch_{epoch + 1}"] = entry

            with (out_dir / "results.json").open("w") as f:
                json.dump(results, f)
            with (out_dir / "train_log.json").open("w") as f:
                json.dump(train_log, f)
            torch.save({"hnet": hnet.state_dict(), "args": vars(args)}, out_dir / "hnet.pt")