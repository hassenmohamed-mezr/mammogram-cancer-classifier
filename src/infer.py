"""Public entry point of the mammography tool.

    from src.infer import predict_mammogram
    result = predict_mammogram("study.dcm")                       # dict, JSON-safe
    result = predict_mammogram(path, decision="high_sensitivity", return_images=True)

Output schema (exactly `Prediction.to_dict()`):
    probability      float 0..1   calibrated score
    logit            float        raw model output
    decision         bool         probability >= threshold
    threshold        float        decision threshold used
    threshold_name   str          high_sensitivity | balanced | high_specificity | custom
    box              [x1,y1,x2,y2] | None   model-attention region, ORIGINAL image pixels
    box_normalized   [x1,y1,x2,y2] | None   same box, 0..1 of the original image
    image_size       [width, height]
    roi_box          [x1,y1,x2,y2] breast ROI used (original pixels)
    roi_source       "yolox" | "otsu" ...
    roi_conf         float | None
    flipped          bool         breast was mirrored so the chest wall is on the left
    timings          dict         seconds per stage
With return_images=True two more keys are added: "image_with_box_png_b64" (full image, red box) and
"preview_jpeg_b64" (data-URI JPEG of the image without the box).

Configuration (arguments, or environment variables when the argument is None):
    HIMDAL_BUNDLE (default weights/himdal_mammo_bundle.pt), HIMDAL_WINNER, HIMDAL_YOLOX,
    HIMDAL_DEVICE, HIMDAL_DECISION.
The box is a Grad-CAM attention region, not a validated lesion location.
"""
from __future__ import annotations

import base64
import os
import threading
import warnings
from pathlib import Path

import cv2
import numpy as np

from .predictor import Predictor, display_image

ROOT = Path(__file__).resolve().parents[1]
_STATE: dict = {"predictor": None}
_LOCK = threading.RLock()                       # the model and its threshold are shared: one prediction at a time


def _parse_decision(value):
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value)
    except ValueError:
        return str(value)


def load_predictor(bundle_path=None, winner_repo=None, yolox_ckpt=None, device=None, decision=None,
                   force: bool = False) -> Predictor:
    """Build (once) and return the shared Predictor. Plain Grad-CAM (cam_pad=0)."""
    with _LOCK:
        if _STATE["predictor"] is not None and not force:
            return _STATE["predictor"]
        bundle_path = bundle_path or os.environ.get("HIMDAL_BUNDLE") or ROOT / "weights" / "himdal_mammo_bundle.pt"
        winner_repo = winner_repo or os.environ.get("HIMDAL_WINNER") or ROOT / "external" / "kaggle_rsna_breast_cancer"
        yolox_ckpt = yolox_ckpt or os.environ.get("HIMDAL_YOLOX") or ROOT / "external" / "yolox_nano_416_roi_torch.pth"
        device = device or os.environ.get("HIMDAL_DEVICE") or None
        decision = _parse_decision(decision if decision is not None else os.environ.get("HIMDAL_DECISION"))
        if not Path(bundle_path).exists():
            raise FileNotFoundError(f"model bundle not found: {bundle_path} (set HIMDAL_BUNDLE)")
        use_yolox = bool(winner_repo and yolox_ckpt and Path(winner_repo).exists() and Path(yolox_ckpt).exists())
        if not use_yolox:
            warnings.warn("YOLOX not configured (HIMDAL_WINNER / HIMDAL_YOLOX): using the simple Otsu crop; "
                          "results may be worse than the YOLOX evaluation pipeline.", RuntimeWarning, stacklevel=2)
        P = Predictor(bundle_path, winner_repo=winner_repo if use_yolox else None,
                      yolox_ckpt=yolox_ckpt if use_yolox else None, device=device, cam_pad=0)
        P.default_decision = decision if decision is not None else P.bundle["default_decision"]
        _STATE["predictor"] = P
        return P


def _to_input(image):
    """path | bytes | numpy array -> something Predictor._load accepts."""
    if isinstance(image, (str, Path)):
        if not Path(image).is_file():
            raise ValueError(f"file not found: {image}")
        return str(image)
    if isinstance(image, (bytes, bytearray, memoryview)):
        raw = bytes(image)
        if raw[128:132] == b"DICM":                       # DICOM needs a file (load_dicom reads from disk)
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".dcm", delete=False) as t:
                t.write(raw)
            return Path(t.name)
        arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        if arr is None:
            raise ValueError("could not decode the image bytes (expected DICOM, PNG or JPEG)")
        return arr
    if isinstance(image, np.ndarray):
        return image
    raise ValueError(f"unsupported image type: {type(image).__name__}")


def _b64_png(bgr) -> str:
    ok, buf = cv2.imencode(".png", bgr)
    return base64.b64encode(buf.tobytes()).decode()


def _b64_jpeg(gray, max_side=1100, quality=85) -> str:
    h, w = gray.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        gray = cv2.resize(gray, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def predict_mammogram(image, decision=None, return_images: bool = False, predictor: Predictor | None = None) -> dict:
    """Full mammogram -> dict with the schema described at the top of this module.

    decision: high_sensitivity | balanced | high_specificity | float 0..1 | None (= default for this service).
    Raises ValueError when the file cannot be read as a mammogram."""
    P = predictor or load_predictor()
    src = _to_input(image)
    try:
        with _LOCK:
            P.set_decision(_parse_decision(decision) if decision not in (None, "") else getattr(P, "default_decision", P.bundle["default_decision"]))
            data = P._load(src)
            r = P.predict(data, draw=return_images)
            out = r.to_dict()
            if out.get("roi_source") == "yolo":
                out["roi_source"] = "yolox"
            if return_images:
                out["image_with_box_png_b64"] = _b64_png(r.image_with_box)
                out["preview_jpeg_b64"] = _b64_jpeg(display_image(data))
    except (KeyError,) as e:                                # unknown threshold name
        raise ValueError(f"unknown decision {decision!r}; use one of {list(P.bundle['thresholds'])} or a number 0..1") from e
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"could not analyse this file: {e}") from e
    finally:
        if isinstance(src, Path):
            src.unlink(missing_ok=True)
    return out
