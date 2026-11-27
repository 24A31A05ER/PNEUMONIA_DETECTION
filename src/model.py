"""Model definition: MobileNetV2 with a binary classification head."""

import torch.nn as nn
from torchvision import models


def build_model(pretrained: bool = True) -> nn.Module:
    """Build a MobileNetV2 classifier with a single-logit output head.

    The network outputs one raw logit per image (shape (N, 1)). Apply a
    sigmoid to obtain P(PNEUMONIA). Train with BCEWithLogitsLoss.

    Args:
        pretrained: If True, load ImageNet weights (requires a network
            connection the first time). Use False for offline tests.
    """
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v2(weights=weights)

    in_features = model.classifier[1].in_features  # 1280
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, 1),
    )
    return model


def freeze_backbone(model: nn.Module) -> None:
    """Freeze all feature-extractor layers so only the head is trained."""
    for param in model.features.parameters():
        param.requires_grad = False