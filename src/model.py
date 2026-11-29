"""The network: a timm ConvNeXt with a single-logit head.

`timm.create_model(..., pretrained=True, num_classes=1)` loads the ImageNet weights and replaces only the classifier.
The model returns ONE logit per image; probability = sigmoid(logit). `forward_features(x)` returns the last
convolutional feature map (B, C, H/32, W/32) - this is what Grad-CAM uses in stage 6.
"""
from __future__ import annotations

import torch


def build_model(cfg: dict):
    import timm
    model = timm.create_model(cfg.get("name", "convnext_tiny"), pretrained=cfg.get("pretrained", True),
                              num_classes=1, drop_path_rate=cfg.get("drop_path", 0.1))
    if cfg.get("grad_checkpointing", False):
        model.set_grad_checkpointing(True)
    return model


def count_params(model) -> str:
    return f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters"


def load_weights(model, path, map_location="cpu"):
    """Load a checkpoint written by train.fit (best.pt / last.pt)."""
    ck = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(ck["model"])
    return ck
