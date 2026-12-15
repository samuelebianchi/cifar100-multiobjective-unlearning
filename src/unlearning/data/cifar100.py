"""CIFAR-100 data: train/validation/test split and the retain/forget sets split for unlearning.

The 50,000 training images are split once into training (45,000 samples) and a validation (5,000 samples). 
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from unlearning.utils import seed_worker

logger = logging.getLogger(__name__)

MEAN = (0.5071, 0.4865, 0.4409)
STD = (0.2673, 0.2564, 0.2762)

# Train/validation split of the 50,000 training images: by default is 90% for training and 10% for validation. 
# The split is fixed (it does not depend on the seed of a run), so that the pretraining and every unlearning run use exactly
# the same validation images.
VAL_FRACTION = 0.1
SPLIT_SEED = 0


def get_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """Build the CIFAR-100 transforms.

    Returns:
        A pair ``(train_tf, eval_tf)``: random crop + horizontal flip + normalization for
        training, normalization only for evaluation.
    """
    normalize = transforms.Normalize(MEAN, STD)
    train_tf = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]
    )
    eval_tf = transforms.Compose([transforms.ToTensor(), normalize])
    return train_tf, eval_tf


def cycle(loader: DataLoader) -> Iterator[Any]:
    """Iterate endlessly over a DataLoader (the forget set is tiny).

    Args:
        loader: The data loader to repeat.

    Yields:
        Batches of ``loader``, restarting from the first one when it is exhausted.
    """
    while True:
        yield from loader


class UnlearningData:
    """CIFAR-100 data for class unlearning.

    The forget set contains all the images of the classes to forget that are in the training part
    of the split. By default the retain set is a random subset, of the same size, of the training
    images of the other classes (``retain_ratio=1``); with ``retain_ratio=r`` it has ``r`` times
    as many images as the forget set, and with ``retain_ratio=None`` it contains all of them.

    Attributes:
        forget_classes: Sorted list of the classes to forget.
        retain_set: Training images of the retained classes used for training (with augmentation)
        forget_set: Training images of the classes to forget (with augmentation).
        train_eval: Whole training set, without augmentation (for evaluation).
        val: Validation set (all the classes), without augmentation.
        test: Whole test set.
        retain_loader: Shuffled loader over ``retain_set``.
        forget_loader: Shuffled loader over ``forget_set``.
        train_eval_loader: Sequential loader over ``train_eval``.
        val_loader: Sequential loader over ``val``.
        test_loader: Sequential loader over ``test``.
    """

    def __init__(
        self,
        root: str | Path,
        forget_classes: Sequence[int],
        retain_bs: int = 128,
        forget_bs: int = 32,
        eval_bs: int = 500,
        num_workers: int = 4,
        download: bool = True,
        retain_ratio: float | None = 1.0,
        seed: int = 42,
    ) -> None:
        """Build the datasets and the data loaders.

        Args:
            root: Directory where CIFAR-100 is stored (or downloaded).
            forget_classes: Labels of the classes to forget.
            retain_bs: Batch size of the retain loader.
            forget_bs: Batch size of the forget loader.
            eval_bs: Batch size of the evaluation loaders.
            num_workers: Number of worker processes of each loader.
            download: Whether to download CIFAR-100 if it is missing.
            retain_ratio: Size of the retain set relative to the forget set. The retain set is
                a random subset of the training images of the retained classes with
                ``round(retain_ratio * len(forget_set))`` images (capped to the number of
                available images). 1 = same size, 2 = twice as large, and so on. If None
                the retain set contains all the images of the retained classes.
            seed: Seed of the retain subset selection and of the shuffling of the loaders.
        """
        self.forget_classes = sorted({int(c) for c in forget_classes})

        # 1. Importing the CIFAR100 dataset
        # The training images are stored with and without augmentation (for training and validation/test)
        # The test images are stored without augmentation
        train_tf, eval_tf = get_transforms()
        train_aug = datasets.CIFAR100(root, train=True, download=download, transform=train_tf)
        train_noaug = datasets.CIFAR100(root, train=True, download=False, transform=eval_tf)
        self.test = datasets.CIFAR100(root, train=False, download=download, transform=eval_tf)

        # 2. Splitting the training images into training and validation set
        # The split is stratified: every class has the same fraction of its images in the validation set
        targets = np.array(train_aug.targets)
        train_idx, val_idx = train_test_split(
            np.arange(len(targets)),
            test_size=VAL_FRACTION,
            stratify=targets,
            random_state=SPLIT_SEED,
        )
        self.train_eval = Subset(train_noaug, train_idx)
        self.val = Subset(train_noaug, val_idx)

        # 3. Splitting the training set into forget set (samples to forget) 
        # and retain set (samples to remember) based on ``forget_classes``

        # Getting the indices of images that belong to the classes to be forgotten and to be remembered
        is_forget = np.isin(targets[train_idx], self.forget_classes)
        forget_idx = train_idx[is_forget]
        retain_idx = train_idx[~is_forget]

        # - The retain set is obtained as a random subset of the retain images
        # selecting the same number of indices from every retained class
        # - The forget set is obtained using all the forget indices from ``forget_idx``
        if retain_ratio is not None:
            if retain_ratio <= 0:
                raise ValueError(f"retain_ratio must be > 0, got {retain_ratio}")
            n_requested = round(retain_ratio * len(forget_idx))
            n_retain = min(n_requested, len(retain_idx))
            if n_retain < n_requested:
                logger.warning(
                    f"only {len(retain_idx)} retain samples available, {n_requested} requested "
                    f"(ratio {retain_ratio} x {len(forget_idx)} forget samples): "
                    "the retain set is capped"
                )

            # The selection is stratified: every retained class has the same number of images
            # (n_retain // n_classes). The remaining images (n_retain % n_classes) are given
            # one each to randomly chosen classes, so that every class appears in the retain set
            rng = np.random.default_rng(seed)  # random generator with a seed 

            retain_classes = np.unique(targets[retain_idx])  # labels of the retained classes
            n_classes = len(retain_classes)  # number of retained classes
            images_per_class = n_retain // n_classes  # images every class gets
            n_extra = n_retain % n_classes  # images left over after the equal split
            
            # Randomly choosing the classes that get one more image
            classes_with_extra = rng.choice(retain_classes, size=n_extra, replace=False)
            selected_idx = []  # indices of the images chosen for the retain set

            for c in retain_classes:
                n_images = images_per_class
                if c in classes_with_extra:
                    n_images = n_images + 1  # this class gets one more image

                # Indices of the available images of the class c
                class_idx = retain_idx[targets[retain_idx] == c]

                # Safety: never ask for more images than the class has
                n_images = min(n_images, len(class_idx))

                # Randomly choosing n_images different images of the class c
                chosen = rng.choice(class_idx, size=n_images, replace=False)
                selected_idx.extend(chosen)

            retain_idx = np.sort(np.array(selected_idx))  # final retain indices

        # Building the forget and retain sets using the indexes
        self.retain_set = Subset(train_aug, retain_idx)
        self.forget_set = Subset(train_aug, forget_idx)

        # 4. Creating the data loaders (one seeded generator per shuffled loader)
        generator_retain = torch.Generator()
        generator_retain.manual_seed(seed)
        generator_forget = torch.Generator()
        generator_forget.manual_seed(seed + 1)
        forget_bs = min(forget_bs, len(self.forget_set))

        self.retain_loader = DataLoader(
            self.retain_set,
            batch_size=retain_bs,
            shuffle=True,
            drop_last=True,
            generator=generator_retain,
            num_workers=num_workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
        )
        self.forget_loader = DataLoader(
            self.forget_set,
            batch_size=forget_bs,
            shuffle=True,
            drop_last=True,
            generator=generator_forget,
            num_workers=num_workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
        )
        self.train_eval_loader = DataLoader(
            self.train_eval,
            batch_size=eval_bs,
            num_workers=num_workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
        )
        self.val_loader = DataLoader(
            self.val,
            batch_size=eval_bs,
            num_workers=num_workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
        )
        self.test_loader = DataLoader(
            self.test,
            batch_size=eval_bs,
            num_workers=num_workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
        )
