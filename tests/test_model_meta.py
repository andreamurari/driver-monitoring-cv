"""Tests for the two-branch model (day 9, step C).

pretrained=False everywhere: no download, and the tests check wiring, not weights.
"""
import torch

from dms.data.meta import N_FEATURES
from dms.models.classifier import (MetaFusionNet, build_model, get_head, get_normalization,
                                   set_backbone_trainable)
from dms.data.transforms import IMAGENET_MEAN, IMAGENET_STD


def test_output_shape():
    # eval(): BatchNorm uses its running statistics, so each image's output does not depend
    # on the rest of the batch, and the forward does not update those statistics
    model = MetaFusionNet(pretrained=False)
    model.eval()
    images = torch.randn(4, 3, 64, 64)
    meta = torch.randn(4, N_FEATURES)
    with torch.no_grad():
        logits = model(images, meta)
    assert logits.shape == (4, 10)



def test_build_model_name():
    model = build_model("resnet18_meta", pretrained=False)
    assert isinstance(model, MetaFusionNet)


def test_head_is_fc_and_normalization_is_imagenet():
    # ImageNet normalization: proof that the timm branch (get_classifier) is not taken
    model = build_model("resnet18_meta", pretrained=False)
    head = get_head(model)
    assert head is model.fc
    mean, std = get_normalization(model)
    assert mean == IMAGENET_MEAN and std == IMAGENET_STD


def test_meta_changes_the_output():
    # Same images, different meta -> different logits: catches a forward that ignores meta
    model = build_model("resnet18_meta", pretrained=False)
    model.eval()
    images = torch.randn(4, 3, 64, 64)
    meta1 = torch.randn(4, N_FEATURES)
    meta2 = torch.randn(4, N_FEATURES)
    with torch.no_grad():
        logits1 = model(images, meta1)
        logits2 = model(images, meta2)
    assert not torch.allclose(logits1, logits2)


def all_trainable(module) -> bool:
    return all(p.requires_grad for p in module.parameters())


def none_trainable(module) -> bool:
    return not any(p.requires_grad for p in module.parameters())


def test_head_phase_freezes_only_the_backbone():
    # The trap: the old function froze everything except fc, leaving meta_mlp random
    model = build_model("resnet18_meta", pretrained=False)
    set_backbone_trainable(model, False)
    assert none_trainable(model.backbone)
    assert all_trainable(model.meta_mlp)
    assert all_trainable(model.fc)


def test_finetune_phase_unfreezes_everything():
    # False first: on a fresh model everything is already trainable, so True alone would
    # pass even if it did nothing
    model = build_model("resnet18_meta", pretrained=False)
    set_backbone_trainable(model, False)
    set_backbone_trainable(model, True)
    assert all_trainable(model)


def test_plain_resnet_unchanged():
    # Protects the baseline: on a plain resnet18 (no `backbone` attribute) only fc stays
    # trainable in the head phase, as before
    model = build_model("resnet18", pretrained=False)
    set_backbone_trainable(model, False)
    for name, param in model.named_parameters():
        assert param.requires_grad == name.startswith("fc."), name
