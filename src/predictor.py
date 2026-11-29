"""Stage 5/6 - the inference pipeline the app calls.

    full mammogram (DICOM / PNG / array)
      -> YOLOX breast ROI + DICOM window            (src/dicom_roi.process, same code that made the training crops)
      -> resize long side to `roi_max_side`         (same as the training crops)
      -> chest wall to the left, fit to the canvas  (src/transforms.preprocess_image; remembers flip/scale/padding)
      -> ConvNeXt logit  +  Grad-CAM                (one forward/backward pass, fp32)
      -> probability = sigmoid(a * logit + b)       (calibration from stage 4)  and  decision = probability >= threshold
      -> Grad-CAM region -> box on the canvas -> back through canvas / flip / resize / ROI offset
         -> box in ORIGINAL image pixels, drawn in red on the full image.

    P = Predictor("himdal_mammo_bundle.pt", winner_repo=..., yolox_ckpt=...)
    r = P.predict("image.dcm")        # r.probability, r.decision, r.box, r.image_with_box (BGR uint8)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

from . import transforms as T
from .bundle import build_model_from_bundle, load_bundle
from .dicom_roi import DicomData, WinnerRoi, apply_window, load_dicom, min_max, process
from .evaluate import apply_platt
from .gradcam import cam_to_box, gradcam, tissue_mask


def _resize_long_side(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def display_image(data: DicomData) -> np.ndarray:
    """The full image as 8-bit grayscale, breast bright on dark, windowed like the crop the model saw."""
    raw = data.raw
    try:
        img = apply_window(raw, data.centers[0], data.widths[0], data.voi_func) if data.widths else min_max(raw) * 255.0
    except Exception:
        img = min_max(raw) * 255.0
    if data.invert:
        img = 255.0 - img
    return np.clip(img, 0, 255).astype(np.uint8)


@dataclass
class Prediction:
    probability: float                  # calibrated, 0..1
    logit: float
    decision: bool                      # probability >= threshold
    threshold: float
    threshold_name: str
    box: tuple                          # (x1, y1, x2, y2) in ORIGINAL image pixels (None if no region)
    image_size: tuple                   # (width, height) of the original image
    roi_box: tuple
    roi_source: str                     # yolo | otsu | full | fallback
    roi_conf: float | None
    flipped: bool                       # the image was mirrored to put the chest wall on the left
    timings: dict = field(default_factory=dict)
    image_with_box: np.ndarray = None   # BGR uint8: full image + red box + banner
    cam_overlay: np.ndarray = None      # BGR uint8: ROI crop + Grad-CAM heat map + box (for checking)
    crop: np.ndarray = None             # uint8 ROI crop

    def to_dict(self) -> dict:
        """JSON-safe summary (no images)."""
        w, h = self.image_size
        b = self.box
        return {"probability": self.probability, "logit": self.logit, "decision": bool(self.decision),
                "threshold": self.threshold, "threshold_name": self.threshold_name,
                "box": None if b is None else [round(v, 1) for v in b],
                "box_normalized": None if b is None else [round(b[0] / w, 4), round(b[1] / h, 4), round(b[2] / w, 4), round(b[3] / h, 4)],
                "image_size": [w, h], "roi_box": list(self.roi_box), "roi_source": self.roi_source,
                "roi_conf": self.roi_conf, "flipped": self.flipped, "timings": self.timings}


class Predictor:
    def __init__(self, bundle_path, winner_repo=None, yolox_ckpt=None, roi=None, device=None,
                 decision=None, cam_rel_thr: float = 0.5, cam_pad: int = 0,
                 display_max_side: int = 1600):
        self.device = torch.device(device or "cuda")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is unavailable. Install the CUDA-enabled PyTorch build "
                "and verify the NVIDIA driver, or set HIMDAL_DEVICE=cpu for an intentional CPU run."
            )
        self.bundle = load_bundle(bundle_path)
        self.model = build_model_from_bundle(self.bundle).to(self.device).eval()
        pp = self.bundle["preprocess"]
        self.canvas, self.chest_wall = tuple(pp["canvas"]), pp["chest_wall"]
        self.mean, self.std, self.roi_max_side = pp["mean"], pp["std"], pp.get("roi_max_side", 2048)
        self.cal = self.bundle["calibration"]
        if roi is None and winner_repo and yolox_ckpt:
            roi = WinnerRoi(winner_repo, yolox_ckpt, device=str(self.device))
        self.roi = roi                  # None -> plain Otsu fallback (weaker: see README)
        self.cam_rel_thr, self.display_max_side = cam_rel_thr, display_max_side
        self.cam_pad = cam_pad
        self.set_decision(decision or self.bundle["default_decision"])

    # -------------------------------------------------------------- decision threshold
    def set_decision(self, decision):
        """decision: a threshold name from the bundle (high_sensitivity / balanced / high_specificity) or a number 0..1."""
        if isinstance(decision, str):
            self.threshold_name, self.threshold = decision, float(self.bundle["thresholds"][decision]["threshold"])
        else:
            self.threshold_name, self.threshold = "custom", float(decision)

    # -------------------------------------------------------------- predict
    def _load(self, image) -> DicomData:
        if isinstance(image, DicomData):
            return image
        if isinstance(image, (str, Path)):
            return load_dicom(str(image))
        a = np.asarray(image)
        if a.ndim == 3:
            a = cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_BGR2GRAY)
        return DicomData(raw=a.astype(np.float32))

    def predict(self, image, decision=None, draw: bool = True, is_crop: bool = False) -> Prediction:
        """image: DICOM / PNG path or array holding the FULL mammogram.
        is_crop=True: the image is ALREADY a breast ROI crop (e.g. a saved training crop): the ROI step is skipped.
        (Running YOLOX again on a crop would cut it a second time and change the score.)"""
        t = {}
        t0 = time.time()
        data = self._load(image)
        H, W = data.raw.shape
        if is_crop:
            crop, info = np.clip(data.raw, 0, 255).astype(np.uint8), {"source": "crop", "conf": None, "box": (0, 0, W, H)}
        else:
            crop, info = process(data, self.roi)                      # YOLOX box + window  (original pixels)
        t["roi"] = time.time() - t0

        crop2 = _resize_long_side(crop, self.roi_max_side)            # what the training PNG crops looked like
        sx, sy = crop2.shape[1] / crop.shape[1], crop2.shape[0] / crop.shape[0]
        canvas, g = T.preprocess_image(crop2, self.canvas, self.chest_wall)
        x = torch.from_numpy(T.to_array(canvas, self.mean, self.std))[None].to(self.device)

        t1 = time.time()
        with torch.no_grad():
            logit = float(self.model(x).reshape(-1)[0])               # the score: plain forward on the unpadded canvas
        cam, _ = gradcam(self.model, x, pad=self.cam_pad)             # the map: may use a padded copy (see gradcam.py)
        t["model+cam"] = time.time() - t1

        prob = float(apply_platt(logit, self.cal))
        if decision is not None:
            self.set_decision(decision)
        positive = prob >= self.threshold

        valid = T.image_mask(g) & tissue_mask(canvas)
        if not valid.any():
            valid = T.image_mask(g)
        cbox, heat = cam_to_box(cam, valid, rel_thr=self.cam_rel_thr)
        box = None
        if cbox is not None:
            bx = T.box_to_original(cbox, g)                           # canvas -> un-pad -> un-flip -> crop2 pixels
            rx, ry = info["box"][0], info["box"][1]
            box = (bx[0] / sx + rx, bx[1] / sy + ry, bx[2] / sx + rx, bx[3] / sy + ry)   # -> original image pixels
            box = (max(box[0], 0.0), max(box[1], 0.0), min(box[2], float(W)), min(box[3], float(H)))

        r = Prediction(probability=prob, logit=logit, decision=bool(positive), threshold=self.threshold,
                       threshold_name=self.threshold_name, box=box, image_size=(W, H), roi_box=tuple(info["box"]),
                       roi_source=info["source"], roi_conf=info["conf"], flipped=bool(g.flipped), timings=t, crop=crop)
        if draw:
            r.image_with_box = self._draw(data, r)
            r.cam_overlay = self._overlay(crop, crop2, canvas, g, heat, cbox)
        t["total"] = time.time() - t0
        return r

    # -------------------------------------------------------------- drawing
    def _draw(self, data: DicomData, r: Prediction) -> np.ndarray:
        gray = display_image(data)
        H, W = gray.shape
        s = min(1.0, self.display_max_side / max(H, W))
        if s < 1:
            gray = cv2.resize(gray, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        th = max(2, round(max(img.shape[:2]) / 400))
        if r.box is not None:
            x1, y1, x2, y2 = (int(round(v * s)) for v in r.box)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), th)
        txt = f"p = {r.probability * 100:.1f}%   threshold ({r.threshold_name}) = {r.threshold * 100:.1f}%   {'ABOVE' if r.decision else 'below'}"
        fs = max(0.5, img.shape[1] / 1400)
        (tw, tl), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, th // 2))
        cv2.rectangle(img, (0, 0), (tw + 16, tl + base + 14), (0, 0, 0), -1)
        cv2.putText(img, txt, (8, tl + 6), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 255) if r.decision else (60, 220, 60), max(1, th // 2), cv2.LINE_AA)
        return img

    def _overlay(self, crop, crop2, canvas, g, heat, cbox) -> np.ndarray:
        """Canvas view (what the network saw) with the heat map and the box: for checking the Grad-CAM, not for the UI."""
        base = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
        if heat is not None:
            hm = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
            base = cv2.addWeighted(base, 0.55, hm, 0.45, 0)
        if cbox is not None:
            cv2.rectangle(base, tuple(int(v) for v in cbox[:2]), tuple(int(v) for v in cbox[2:]), (0, 0, 255), 3)
        return base
