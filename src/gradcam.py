"""Stage 6 - Grad-CAM on the last convolutional stage and the suspicious-region box.

For a ConvNeXt, `forward_features(x)` is the last conv stage: (1, C, H/32, W/32) = (1, 768, 32, 20) for a
1024 x 640 input. Grad-CAM weights each channel by the mean gradient of the logit with respect to it:

    cam = ReLU( sum_c  mean_hw(d logit / d F_c)  *  F_c )

The map is coarse (one cell = 32 canvas pixels). It is up-sampled to the canvas, restricted to breast tissue (the
padding and the black background cannot be "suspicious"), thresholded at a fraction of its peak, and the connected
region with the most activation becomes the box. It shows WHERE the network looked to produce its score; the
data has no lesion annotations, so the box has not been validated against real lesions.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def gradcam(model, x: torch.Tensor, pad: int = 0):
    """x: (1, 3, H, W). Returns (cam (h, w) float32 >= 0, logit of the tensor that was passed through the net).

    pad > 0: the image is reflect-padded by `pad` pixels on every side before the pass and the padding cells are
    cut from the map afterwards. Convolutions treat the image border differently (zero padding), which makes the
    map light up along the borders; with the padding those artefacts fall outside the part we keep.
    The score itself must come from a normal forward pass on the unpadded image (the Predictor does that)."""
    model.eval()
    if pad:
        x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    x = x.clone().requires_grad_(True)
    with torch.enable_grad():
        feats = model.forward_features(x)
        logit = model.forward_head(feats).reshape(-1)[0]
        grad = torch.autograd.grad(logit, feats)[0]
    w = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * feats).sum(dim=1))[0]
    if pad:
        stride = round(x.shape[2] / cam.shape[0])
        c = pad // stride
        if c > 0:
            cam = cam[c:-c, c:-c]
    return cam.detach().float().cpu().numpy(), float(logit.detach())


def tissue_mask(canvas: np.ndarray, thr: int = 10) -> np.ndarray:
    """True on breast tissue of the canvas (not on the black background)."""
    m = (canvas > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    return m.astype(bool)


def cam_to_box(cam: np.ndarray, valid: np.ndarray, rel_thr: float = 0.5, margin: float = 0.02, min_side: float = 0.15):
    """cam (h, w) -> (box (x1, y1, x2, y2) in canvas pixels or None, heatmap (canvas size, 0..1)).

    rel_thr : keep pixels with cam >= rel_thr * peak (higher = tighter box)
    margin  : box padding, fraction of the canvas width
    min_side: smallest box side, fraction of the canvas width
    """
    ch, cw = valid.shape
    up = cv2.resize(cam.astype(np.float32), (cw, ch), interpolation=cv2.INTER_LINEAR)
    up = np.where(valid, np.maximum(up, 0.0), 0.0).astype(np.float32)
    peak = float(up.max())
    if peak <= 0:
        return None, up
    heat = up / peak
    n, lab, stats, _ = cv2.connectedComponentsWithStats((heat >= rel_thr).astype(np.uint8), connectivity=8)
    best = max(range(1, n), key=lambda i: float(heat[lab == i].sum()))
    x, y, w, h = (int(stats[best, k]) for k in (0, 1, 2, 3))
    cx, cy = x + w / 2.0, y + h / 2.0
    pad = margin * cw
    w, h = max(w + 2 * pad, min_side * cw), max(h + 2 * pad, min_side * cw)
    x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    return (float(max(x1, 0)), float(max(y1, 0)), float(min(x2, cw)), float(min(y2, ch))), heat
