"""Data loading and preprocessing utilities for chest X-ray images."""

from pathlib import Path
from typing import List, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

IMAGE_SIZE: Tuple[int, int] = (224, 224)
IMAGENET_MEAN: List[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: List[float] = [0.229, 0.224, 0.225]

# ImageFolder assigns indices alphabetically: NORMAL -> 0, PNEUMONIA -> 1.
CLASS_NAMES: List[str] = ["NORMAL", "PNEUMONIA"]


def rgb_loader(path: str) -> Image.Image:
    """Open an image and explicitly convert it to 3-channel RGB.

    Chest X-rays are frequently stored as 1-channel grayscale, while
    ImageNet-pretrained models expect 3 channels.
    """
    with Image.open(path) as img:
        return img.convert("RGB")


def get_eval_transform() -> transforms.Compose:
    """Deterministic transform used for validation, testing and inference."""
    return transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_train_transform() -> transforms.Compose:
    """Transform with light augmentation for training."""
    return transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.RandomRotation(10),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def preprocess_image(image_path: str) -> torch.Tensor:
    """Load a single image and return a tensor of shape (1, 3, 224, 224)."""
    image = rgb_loader(str(image_path))
    tensor = get_eval_transform()(image)
    return tensor.unsqueeze(0)


def compute_pos_weight(dataset: datasets.ImageFolder) -> torch.Tensor:
    """Compute `pos_weight` for BCEWithLogitsLoss to handle class imbalance.

    pos_weight = (# negative samples) / (# positive samples), where the
    positive class is PNEUMONIA (index 1). Because PNEUMONIA is the majority
    class (~3x NORMAL), this value is below 1.0 (about 0.34), which
    down-weights the majority class.
    """
    targets = torch.tensor(dataset.targets)
    num_pos = (targets == 1).sum().item()
    num_neg = (targets == 0).sum().item()
    if num_pos == 0 or num_neg == 0:
        return torch.tensor(1.0)
    return torch.tensor(num_neg / num_pos, dtype=torch.float32)


def get_dataloaders(
    data_dir: str, batch_size: int = 32
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Build train, validation and test DataLoaders.

    Expects the Kaggle Chest X-Ray layout:
        data_dir/{train,val,test}/{NORMAL,PNEUMONIA}/*.jpeg

    Returns:
        (train_loader, val_loader, test_loader)
    """
    root = Path(data_dir)
    for split in ("train", "val", "test"):
        if not (root / split).is_dir():
            raise FileNotFoundError(
                f"Expected directory '{root / split}' was not found."
            )

    train_ds = datasets.ImageFolder(
        str(root / "train"), transform=get_train_transform(), loader=rgb_loader
    )
    val_ds = datasets.ImageFolder(
        str(root / "val"), transform=get_eval_transform(), loader=rgb_loader
    )
    test_ds = datasets.ImageFolder(
        str(root / "test"), transform=get_eval_transform(), loader=rgb_loader
    )

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader