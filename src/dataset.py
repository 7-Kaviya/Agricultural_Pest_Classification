"""
Dataset loading utilities.

Expects images laid out as:
    data/agricultural-pests-image-dataset/<class_name>/<image>.jpg

This is the standard layout of the Kaggle "Agricultural Pests Image Dataset"
and matches torchvision.datasets.ImageFolder's expected structure directly.
"""
import json
import os

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from config import (
    BATCH_SIZE,
    CLASS_NAMES_PATH,
    DATA_DIR,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_WORKERS,
    RANDOM_SEED,
    TEST_SPLIT,
    VAL_SPLIT,
)


def get_train_transforms():
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def get_eval_transforms():
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class TransformedSubset(torch.utils.data.Dataset):
    """Wraps a Subset so train/val/test splits can each use different transforms."""

    def __init__(self, subset: Subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        image, label = self.subset[idx]
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def build_datasets(data_dir: str = DATA_DIR):
    """
    Loads the full dataset with no transform applied yet, splits it into
    train/val/test by index, then wraps each split with the appropriate
    transform pipeline.
    """
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"Dataset directory not found at '{data_dir}'.\n"
            "Run `python src/download_data.py` first, or manually download the "
            "dataset from Kaggle and place the class folders under that path."
        )

    base_dataset = datasets.ImageFolder(data_dir, transform=None)
    class_names = base_dataset.classes

    # Persist class name -> index mapping so inference.py stays consistent
    os.makedirs(os.path.dirname(CLASS_NAMES_PATH), exist_ok=True)
    with open(CLASS_NAMES_PATH, "w") as f:
        json.dump(class_names, f, indent=2)

    n_total = len(base_dataset)
    n_test = int(n_total * TEST_SPLIT)
    n_val = int(n_total * VAL_SPLIT)
    n_train = n_total - n_val - n_test

    generator = torch.Generator().manual_seed(RANDOM_SEED)
    train_subset, val_subset, test_subset = torch.utils.data.random_split(
        base_dataset, [n_train, n_val, n_test], generator=generator
    )

    train_dataset = TransformedSubset(train_subset, get_train_transforms())
    val_dataset = TransformedSubset(val_subset, get_eval_transforms())
    test_dataset = TransformedSubset(test_subset, get_eval_transforms())

    print(
        f"Dataset loaded: {n_total} images total | "
        f"train={n_train} val={n_val} test={n_test} | classes={class_names}"
    )

    return train_dataset, val_dataset, test_dataset, class_names


def build_dataloaders(data_dir: str = DATA_DIR):
    train_ds, val_ds, test_ds, class_names = build_datasets(data_dir)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True,
    )

    return train_loader, val_loader, test_loader, class_names
