"""Stage 2 - image preprocessing and augmentation (numpy + OpenCV only).

One code path is used for training, evaluation and the app:

    gray uint8 image --> preprocess_image() --> canvas (H, W) uint8  +  Geometry
    canvas --> [augment()  train only] --> to_array() --> float32 (3, H, W), ImageNet-normalised

`Geometry` records every step (flip, scale, padding) so a box found on the canvas
(e.g. from Grad-CAM) can be mapped back onto the ORIGINAL image with box_to_original().

Canonical orientation: the chest wall is always on one side (config `chest_wall`, default left),
decided from the pixels themselves, because an uploaded image has no laterality metadata.
There is NO random horizontal flip in the augmentations for that reason.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import cv2
import numpy as np

CANVAS = (1024, 640)            # (height, width)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ------------------------------------------------------------------------------ I/O
def read_gray(path: str) -> np.ndarray:
    """Read any image file as an 8-bit grayscale array (H, W)."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    return img


# ------------------------------------------------------------------------ orientation
def chest_wall_side(img: np.ndarray, thr: int = 12, strip: float = 0.08, min_gap: float = 0.05) -> str:
    """Which side of the image the chest wall is on ('left' / 'right').

    The chest-wall edge is covered by tissue along (almost) the whole image height, while the
    nipple side is mostly black background. So compare how much foreground sits in a thin strip
    along each vertical edge. When the two edges look alike, fall back to the intensity centre
    of mass (the breast is thicker near the chest wall).
    """
    h, w = img.shape
    small = cv2.resize(img, (max(w // 8, 16), max(h // 8, 16)), interpolation=cv2.INTER_AREA)
    fg = small > thr
    k = max(1, int(round(small.shape[1] * strip)))
    left, right = fg[:, :k].mean(), fg[:, -k:].mean()
    if abs(left - right) >= min_gap:
        return "left" if left > right else "right"
    col = small.astype(np.float32).sum(0)
    x = float((col * np.arange(col.size)).sum() / max(col.sum(), 1e-6) / col.size)
    return "right" if x > 0.5 else "left"


# ------------------------------------------------------------------------------ geometry
@dataclass
class Geometry:
    """Everything needed to map canvas coordinates back to the original image."""
    orig_h: int
    orig_w: int
    flipped: bool      # horizontally flipped to reach the canonical orientation
    scale: float       # canvas_px = scale * original_px
    new_h: int         # size of the resized image inside the canvas
    new_w: int
    x0: int            # offset of the resized image inside the canvas
    y0: int
    canvas_h: int
    canvas_w: int

    def as_dict(self) -> dict:
        return asdict(self)


def fit_to_canvas(img: np.ndarray, canvas=CANVAS, chest_wall: str = "left"):
    """Resize keeping the aspect ratio, then pad with black. The image is anchored to the top and to
    the chest-wall side, so the padding is always at the bottom / nipple side."""
    ch, cw = canvas
    h, w = img.shape
    s = min(ch / h, cw / w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    small = cv2.resize(img, (nw, nh), interpolation=interp)
    out = np.zeros((ch, cw), np.uint8)
    x0 = 0 if chest_wall == "left" else cw - nw
    out[0:nh, x0:x0 + nw] = small
    return out, s, nh, nw, x0, 0


def preprocess_image(img: np.ndarray, canvas=CANVAS, chest_wall: str = "left"):
    """gray uint8 (H, W) -> (canvas uint8 (ch, cw), Geometry)."""
    h, w = img.shape
    flipped = chest_wall_side(img) != chest_wall
    if flipped:
        img = np.ascontiguousarray(img[:, ::-1])
    out, s, nh, nw, x0, y0 = fit_to_canvas(img, canvas, chest_wall)
    return out, Geometry(h, w, flipped, s, nh, nw, x0, y0, canvas[0], canvas[1])


def box_to_original(box, g: Geometry):
    """Map a box on the canvas back to the original image.

    box: (x1, y1, x2, y2) in canvas pixels  ->  (x1, y1, x2, y2) in ORIGINAL image pixels.
    Parts of the box that fall in the padding are clipped away.
    """
    x1, y1, x2, y2 = box
    x1, x2 = np.clip([x1 - g.x0, x2 - g.x0], 0, g.new_w) / g.scale
    y1, y2 = np.clip([y1 - g.y0, y2 - g.y0], 0, g.new_h) / g.scale
    if g.flipped:
        x1, x2 = g.orig_w - x2, g.orig_w - x1
    return float(x1), float(y1), float(x2), float(y2)


def image_mask(g: Geometry) -> np.ndarray:
    """Boolean canvas mask: True where the resized image is (False in the padding)."""
    m = np.zeros((g.canvas_h, g.canvas_w), bool)
    m[g.y0:g.y0 + g.new_h, g.x0:g.x0 + g.new_w] = True
    return m


# ---------------------------------------------------------------------------- augment
def augment(canvas: np.ndarray, rng: np.random.Generator, cfg: dict) -> np.ndarray:
    """Light, label-safe augmentation on the canvas: small affine + brightness/contrast/gamma.
    No horizontal flip (orientation is normalised). Padding stays black."""
    if rng.random() > cfg.get("p", 0.8):
        return canvas
    ch, cw = canvas.shape
    ang = rng.uniform(-cfg.get("rotate_deg", 8), cfg.get("rotate_deg", 8))
    sc = rng.uniform(*cfg.get("scale", (0.92, 1.08)))
    sh = cfg.get("shift", 0.04)
    M = cv2.getRotationMatrix2D((cw / 2, ch / 2), ang, sc)
    M[0, 2] += rng.uniform(-sh, sh) * cw
    M[1, 2] += rng.uniform(-sh, sh) * ch
    x = cv2.warpAffine(canvas, M, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    f = x.astype(np.float32) / 255.0
    g = rng.uniform(*cfg.get("gamma", (0.85, 1.15)))
    f = f ** g
    c = 1 + rng.uniform(-cfg.get("contrast", 0.15), cfg.get("contrast", 0.15))
    b = rng.uniform(-cfg.get("brightness", 0.12), cfg.get("brightness", 0.12))
    f = np.where(x > 0, (f - 0.5) * c + 0.5 + b, 0)          # keep the black background black
    return (np.clip(f, 0, 1) * 255).astype(np.uint8)


# ---------------------------------------------------------------------------- tensors
def to_array(canvas: np.ndarray, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> np.ndarray:
    """canvas uint8 (H, W) -> float32 (3, H, W): replicate the channel, then normalise."""
    f = canvas.astype(np.float32) / 255.0
    out = np.stack([(f - m) / s for m, s in zip(mean, std)], axis=0)
    return np.ascontiguousarray(out, dtype=np.float32)
