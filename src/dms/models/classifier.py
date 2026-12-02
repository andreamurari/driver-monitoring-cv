"""Classifiers with a pretrained backbone (transfer learning): torchvision ResNets, timm ViT."""
from __future__ import annotations

import timm
import torch
from torch import nn
from torchvision import models

from dms.data.meta import N_FEATURES

NUM_CLASSES = 10
VIT_NAME = "vit_small_patch16_224.augreg_in21k_ft_in1k"  # ViT-S/16, pretrained on ImageNet-21k, then 1k


def build_model(
    name: str = "resnet18", num_classes: int = NUM_CLASSES, pretrained: bool = True
) -> nn.Module:
    """Pretrained backbone with the head replaced by one with `num_classes` outputs."""
    if name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
    elif name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
    elif name == "resnet18_meta":
        return MetaFusionNet(num_classes=num_classes, pretrained=pretrained)
    elif name == "vit_s16":
        model = timm.create_model(VIT_NAME, pretrained=pretrained, num_classes=num_classes)
        return model
    else:
        raise ValueError(f"modello sconosciuto: {name}")

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


class MetaFusionNet(nn.Module):
    """Two branches (day 9, step C): ResNet18 on the image + a small MLP on the 30 metadata
    numbers; their features are concatenated and a linear head gives the 10 logits.

        image (B, 3, H, W) -> backbone -> (B, 512) --+
                                                     +-- cat (B, 576) -> fc -> (B, 10)
        meta  (B, 30)      -> meta_mlp -> (B, 64)  --+

    Attribute names matter elsewhere:
    - `fc` is the head, so get_head works unchanged (as for torchvision ResNets)
    - `backbone` is what set_backbone_trainable freezes in the head phase (step 3)
    - NO get_classifier method: get_normalization would take this for a timm model
    """

    def __init__(self, num_classes: int = NUM_CLASSES, pretrained: bool = True,
                 meta_dim: int = N_FEATURES, meta_hidden: int = 64):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        feat_dim = backbone.fc.in_features  # 512 for resnet18; read before replacing fc
        backbone.fc = nn.Identity()  # the backbone now outputs features, not ImageNet logits
        self.backbone = backbone

        # BatchNorm1d at the input: a learned StandardScaler, as in step B
        self.meta_mlp = nn.Sequential(
            nn.BatchNorm1d(meta_dim),
            nn.Linear(meta_dim, meta_hidden),
            nn.ReLU(),
            nn.Linear(meta_hidden, meta_hidden),
            nn.ReLU(),
        )
        self.fc = nn.Linear(feat_dim + meta_hidden, num_classes)

    def forward(self, image: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        image_features = self.backbone(image)
        meta_features = self.meta_mlp(meta)
        combined_features = torch.cat((image_features, meta_features), dim=1)  # (B, 512 + 64)
        return self.fc(combined_features)


def get_head(model: nn.Module) -> nn.Module:
    """The head module, for any model built here."""
    head = model.get_classifier() if hasattr(model, "get_classifier") else model.fc
    return head


def get_normalization(model: nn.Module) -> tuple[tuple, tuple]:
    """(mean, std) used in the model's pretraining."""
    if hasattr(model, "get_classifier"):
        import timm

        cfg = timm.data.resolve_model_data_config(model)
        return cfg["mean"], cfg["std"]
    else:
        from dms.data.transforms import IMAGENET_MEAN, IMAGENET_STD

        return IMAGENET_MEAN, IMAGENET_STD


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze (trainable=False) or unfreeze the backbone; the head always stays trainable.

    Two cases:
    - model with a `backbone` attribute (MetaFusionNet): only the backbone is frozen;
      everything else (meta_mlp AND fc) stays trainable, so the head phase also trains
      the metadata branch instead of leaving it random
    - any other model (torchvision ResNet, timm ViT): as before, everything frozen except
      the head
    """
    if hasattr(model, "backbone"):
        # Start from "all trainable", then set the backbone: the result depends only on
        # `trainable`, not on earlier calls
        for param in model.parameters():
            param.requires_grad = True
        for param in model.backbone.parameters():
            param.requires_grad = trainable
        return  # the branch below would freeze meta_mlp again

    for param in model.parameters():
        param.requires_grad = trainable
    for param in get_head(model).parameters():
        param.requires_grad = True


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """(total parameters, trainable parameters)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
