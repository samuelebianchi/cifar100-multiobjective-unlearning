"""Train the Pareto HyperNetwork for CIFAR-100 class unlearning.

Run from the repo root:  python scripts/train_phn.py --help
"""

import argparse
from pathlib import Path

from unlearning.constants import HN_NUM_WS
from unlearning.trainer import train
from unlearning.utils import save_args, set_logger, set_seed


def get_args() -> argparse.Namespace:
    """Parse the command-line arguments.

    Returns:
        The parsed arguments.
    """
    p = argparse.ArgumentParser(description="PHN for CIFAR-100 class unlearning")
    p.add_argument("--data-root", type=str, default="data")
    p.add_argument("--forget-classes", type=int, nargs="+", default=[0])
    p.add_argument(
        "--base-ckpt",
        type=str,
        required=True,
        help="pretrained ResNet18 state_dict (theta_0): the hypernetwork learns a correction "
        "added to its weights, and it is the reference of the KL retain loss",
    )
    p.add_argument("--solver", type=str, choices=["ls", "epo"], default="ls")
    p.add_argument("--forget-loss", type=str, choices=["uniform", "neg_ce"], default="uniform")
    p.add_argument(
        "--retain-loss",
        type=str,
        choices=["ce", "kl"],
        default="ce",
        help="ce: cross-entropy on labels; kl: KL(p_theta0 || p_theta)",
    )
    p.add_argument("--n-epochs", type=int, default=50)
    p.add_argument("--alpha", type=float, default=0.2, help="Dirichlet alpha for rays")
    p.add_argument("--hn-size", type=str, choices=list(HN_NUM_WS), default="11M")
    p.add_argument("--w-dim", type=int, default=10000)
    p.add_argument(
        "--w-init-std",
        type=float,
        default=0.0001,
        help="std of W init;s",
    )
    p.add_argument("--ray-hidden", type=int, default=100)
    p.add_argument(
        "--full-retain",
        action="store_true",
        help="use all the samples of the retained classes as retain set "
        "(default: random subset as large as the forget set; see --retain-ratio)",
    )
    p.add_argument(
        "--retain-ratio",
        type=float,
        default=None,
        help="retain set size / forget set size (1 = same size, 2 = twice, ...); "
        "default 1; incompatible with --full-retain",
    )
    p.add_argument("--retain-bs", type=int, default=128)
    p.add_argument("--forget-bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument(
        "--delta-l2",
        type=float,
        default=0.0,
        help="coefficient of lambda * |theta - theta_0|^2 added to the retain objective "
        ": among the models that preserve the retain behaviour it favours "
        "the one closest to the original model",
    )
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument(
        "--n-rays",
        type=int,
        default=11,
        help="interior evaluation rays; the extremes (1,0) and (0,1) are always added",
    )
    p.add_argument("--no-train-eval", action="store_true")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--no-cuda", action="store_true")
    p.add_argument("--gpus", type=str, default="0")
    p.add_argument("--out-dir", type=str, default="outputs/unlearning")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    """Parse the command line, save the configuration of the run and train."""
    args = get_args()
    set_seed(args.seed)

    # The messages of the run are saved in the output folder, together with the other files of the run
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_logger(out_dir / "train.log")

    save_args(folder=args.out_dir, args=args)
    train(args)


if __name__ == "__main__":
    main()