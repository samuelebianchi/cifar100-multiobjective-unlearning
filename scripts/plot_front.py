"""Table + plots of the retain/forget trade-off from the results of a run.

python scripts/plot_front.py outputs/ls_c0 [--epoch 50] [--split val|test|train]
"""

import argparse

from unlearning.evaluation.plots import plot_front


def main() -> None:
    """Parse the command line and plot the results of a run."""
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--epoch", type=int, default=None, help="default: last evaluated epoch")
    ap.add_argument("--split", default="val", choices=["val", "test", "train"])
    args = ap.parse_args()
    plot_front(args.run_dir, args.epoch, args.split)


if __name__ == "__main__":
    main()