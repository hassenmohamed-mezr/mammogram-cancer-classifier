"""Command line:  python -m src.predict_cli IMAGE --bundle weights/himdal_mammo_bundle.pt [--winner DIR --ckpt FILE]
Writes IMAGE_result.png (full image with the red box) and prints the JSON summary."""
import argparse
import json
from pathlib import Path

import cv2

from .predictor import Predictor

ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("--bundle", required=True)
ap.add_argument("--winner", help="clone of dangnh0611/kaggle_rsna_breast_cancer (branch reproduce)")
ap.add_argument("--ckpt", help="yolox_nano_416_roi_torch.pth")
ap.add_argument("--decision", default=None, help="high_sensitivity | balanced | high_specificity | a number 0..1")
ap.add_argument("--out", default=None)
a = ap.parse_args()
dec = None if a.decision is None else (float(a.decision) if a.decision.replace(".", "", 1).isdigit() else a.decision)
r = Predictor(a.bundle, winner_repo=a.winner, yolox_ckpt=a.ckpt, decision=dec).predict(a.image)
out = Path(a.out or Path(a.image).with_name(Path(a.image).stem + "_result.png"))
cv2.imwrite(str(out), r.image_with_box)
print(json.dumps({**r.to_dict(), "image_out": str(out)}, indent=2))
