"""Command line:  python -m src.predict_cli IMAGE [--bundle FILE] [--winner DIR --ckpt FILE] [--decision ...]
Prints the JSON result; with --out also writes the full image with the red box."""
import argparse
import base64
import json

from .infer import load_predictor, predict_mammogram

ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("--bundle", help="default: $HIMDAL_BUNDLE or weights/himdal_mammo_bundle.pt")
ap.add_argument("--winner", help="clone of dangnh0611/kaggle_rsna_breast_cancer (branch reproduce)")
ap.add_argument("--ckpt", help="yolox_nano_416_roi_torch.pth")
ap.add_argument("--decision", default=None, help="high_sensitivity | balanced | high_specificity | a number 0..1")
ap.add_argument("--out", default=None, help="PNG path for the image with the red box")
a = ap.parse_args()
P = load_predictor(a.bundle, a.winner, a.ckpt)
res = predict_mammogram(a.image, decision=a.decision, return_images=bool(a.out), predictor=P)
if a.out:
    open(a.out, "wb").write(base64.b64decode(res.pop("image_with_box_png_b64")))
    res.pop("preview_jpeg_b64", None)
    res["image_out"] = a.out
print(json.dumps(res, indent=2))
