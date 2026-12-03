"""Pretrained backbones with a new classification head."""
from torch import nn
from torchvision import models


def build_model(name, num_classes, pretrained=True):
    if name == "mobilenet":
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "efficientnet":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"Unknown model '{name}'. Choose mobilenet, resnet18 or efficientnet.")
    return model


def get_target_layer(model, name):
    """Last conv block: it still has spatial info, so Grad-CAM can localise."""
    if name == "resnet18":
        return model.layer4[-1]
    return model.features[-1]  # mobilenet and efficientnet
