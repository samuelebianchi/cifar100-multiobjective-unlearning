# Pareto HyperNetworks for Multi-Objective Machine Unlearning

Class unlearning on **CIFAR-100** with a **ResNet18**, treated as a two-objective problem
(*retain* vs *forget*) whose Pareto front is learned by a single
[Pareto HyperNetwork](https://arxiv.org/abs/2010.04104) (PHN): the hypernetwork takes a preference
ray `[w_retain, w_forget]` and generates the weights of the ResNet18 for that trade-off.

The project builds upon the official implementation of PHN
([AvivNavon/pareto-hypernetworks](https://github.com/AvivNavon/pareto-hypernetworks)).

<p align="center">
  <img src="https://github.com/AvivNavon/pareto-hypernetworks/blob/master/resources/phn.png" width="350">
</p>

## Project structure

```
.
├── src/unlearning/          # the package (pip install -e .)
│   ├── constants.py         # NUM_CLASSES, hypernetwork sizes
│   ├── losses.py            # retain / forget objectives
│   ├── trainer.py           # training loop of the PHN
│   ├── data/                # CIFAR-100 transforms, retain/forget splits, loaders
│   ├── models/              # ResNet18 target, hypernetwork
│   ├── solvers/             # linear scalarization and EPO (from the PHN authors)
│   ├── evaluation/          # evaluation of the hypernetwork / of a classifier, plots
│   └── utils/               # seed, logging/device helpers, preference rays
├── scripts/                 # command-line entry points
│   ├── pretrain.py          # train the ResNet18 to unlearn from
│   ├── train_phn.py         # train the hypernetwork
│   └── plot_front.py        # table + plots of a run
├── data/                    # CIFAR-100, downloaded here (git-ignored)
├── checkpoints/             # pretrained weights (git-ignored)
└── outputs/                 # results of the runs (git-ignored)
```

## Install

```bash
git clone https://github.com/samuelebianchi/cifar100-multiobjective-unlearning.git
cd cifar100-multiobjective-unlearning
pip install -e .
```

## Run

All commands are launched from the repository root.

```bash
# 1. model to unlearn from
python scripts/pretrain.py --out checkpoints/resnet18_cifar100.pt

# 2. train the hypernetwork (forget class 4)
python scripts/train_phn.py --base-ckpt checkpoints/resnet18_cifar100.pt \
    --forget-classes 4 --out-dir outputs/my_run

# 3. table and plots of the run
python scripts/plot_front.py outputs/my_run
```

Every script accepts `--help`. On a machine with several GPUs, select one with
`CUDA_VISIBLE_DEVICES=<id>` (and `--gpus 0`).

## Citation

If you find the original Pareto HyperNetworks implementation useful in your research, please consider citing the following paper:

```bibtex
@inproceedings{
navon2021learning,
title={Learning the Pareto Front with Hypernetworks},
author={Aviv Navon and Aviv Shamsian and Gal Chechik and Ethan Fetaya},
booktitle={International Conference on Learning Representations},
year={2021},
url={https://openreview.net/forum?id=NjF772F4ZZR}
}
```

## Acknowledgements

This project is based on the official implementation of **Pareto HyperNetworks**, originally developed by Aviv Navon, Aviv Shamsian, Gal Chechik, and Ethan Fetaya.

- Original repository: https://github.com/AvivNavon/pareto-hypernetworks
- Original paper: *Learning the Pareto Front with Hypernetworks* (ICLR 2021).

The parts derived from the original implementation are `src/unlearning/solvers/` (linear scalarization and EPO, the latter from [dbmptr/EPOSearch](https://github.com/dbmptr/EPOSearch)), `src/unlearning/utils/` (seed, logging, rays) and the structure of the hypernetwork in `src/unlearning/models/hypernetwork.py`. The original implementation is distributed under the MIT License. The original copyright and license notices are retained in this repository. Please refer to the `LICENSE` file for the full license text.

The rest of the code extends the original implementation to investigate multi-objective machine unlearning on CIFAR-100.
