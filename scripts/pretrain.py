"""Standard CIFAR-100 training of the reference ResNet18 (the model to unlearn from).

The network is trained on the training set obtained from the train/validation split (45,000 images) and
monitored on the validation part (5,000 images). The test set is at the end after the training phase.

Run from the repo root:  python scripts/pretrain.py --out checkpoints/resnet18_cifar100.pt
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from unlearning.constants import NUM_CLASSES
from unlearning.data import SPLIT_SEED, VAL_FRACTION, get_transforms
from unlearning.evaluation import test_acc
from unlearning.models import build_reference_resnet18
from unlearning.utils import get_device, set_logger, set_seed


def get_args() -> argparse.Namespace:
    """Read the command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--out", default="checkpoints/resnet18_cifar100.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--bs", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()

def main() -> None:
    """Train the ResNet18 on CIFAR-100 and save its state dict."""
    args = get_args()
    set_seed(args.seed)
    set_logger()
    device = get_device(gpus=args.gpus)

    # 1. Importing the CIFAR100 dataset
    # The training images are stored with and without augmentation (for training and validation/test)
    # The test images are stored without augmentation
    train_tf, eval_tf = get_transforms()
    train_aug = datasets.CIFAR100(args.data_root, train=True, download=True, transform=train_tf)
    train_noaug = datasets.CIFAR100(args.data_root, train=True, download=False, transform=eval_tf)
    test_data = datasets.CIFAR100(args.data_root, train=False, download=True, transform=eval_tf)

    # Splitting the training in train/val split as in `UnlearningData`
    targets = np.array(train_aug.targets)
    train_idx, val_idx = train_test_split(
        np.arange(len(targets)),
        test_size=VAL_FRACTION,
        stratify=targets,
        random_state=SPLIT_SEED,
    )
    train_set = Subset(train_aug, train_idx)
    val_set = Subset(train_noaug, val_idx)

    train_loader = DataLoader(
        train_set,
        batch_size=args.bs,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=500, shuffle=False, num_workers=args.num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_data, batch_size=500, shuffle=False, num_workers=args.num_workers, pin_memory=True
    )
    print(f"train: {len(train_set)} images | validation: {len(val_set)} images")

    # model, optimizer, learning rate schedule
    model = build_reference_resnet18(NUM_CLASSES).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd, nesterov=True
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training of the model: the progress is monitored on the validation set
    for epoch in range(args.epochs):
        model.train()
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            loss = F.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()

        scheduler.step()

        is_last_epoch = epoch == args.epochs - 1
        if (epoch + 1) % 5 == 0 or is_last_epoch:
            val_accuracy = test_acc(model, val_loader, device)
            print(f"epoch {epoch + 1}/{args.epochs} validation acc {val_accuracy:.4f}")

    # Saving the model
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out)
    print("saved", args.out)

    # Printing the accuracy on the test set
    print(f"final test acc {test_acc(model, test_loader, device):.4f}")


if __name__ == "__main__":
    main()
