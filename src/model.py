"""
Model definition: a pretrained ImageNet backbone with a new classification
head for the 12 pest classes. Supports ResNet50 and EfficientNet-B0.
"""
import torch.nn as nn
from torchvision import models

from config import BACKBONE, NUM_CLASSES


def build_model(backbone: str = BACKBONE, num_classes: int = NUM_CLASSES, pretrained: bool = True):
    if backbone == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes),
        )
        backbone_params = [p for name, p in model.named_parameters() if not name.startswith("fc")]

    elif backbone == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes),
        )
        backbone_params = [
            p for name, p in model.named_parameters() if not name.startswith("classifier")
        ]

    else:
        raise ValueError(f"Unknown backbone '{backbone}'. Use 'resnet50' or 'efficientnet_b0'.")

    return model, backbone_params


def set_backbone_trainable(model, backbone: str, trainable: bool):
    """Freeze/unfreeze all layers except the classification head."""
    head_prefix = "fc" if backbone == "resnet50" else "classifier"
    for name, param in model.named_parameters():
        if not name.startswith(head_prefix):
            param.requires_grad = trainable
