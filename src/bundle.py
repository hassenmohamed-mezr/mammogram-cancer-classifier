"""Stage 5 - one file that carries everything inference needs.

A bundle (`himdal_mammo_bundle.pt`) holds the weights AND the choices made in stages 2-4, so the app can never
mix weights with the wrong preprocessing, calibration or threshold:

    model        architecture name (timm) used to rebuild the network
    state_dict   the trained weights (best epoch of the selected run)
    preprocess   canvas size, chest-wall side, mean/std, ROI crop max side (must match training)
    calibration  Platt a, b: probability = sigmoid(a * logit + b)   (fitted on val, stage 4)
    thresholds   named decision thresholds on that probability (chosen on val, stage 4)
    default_decision   which named threshold the app uses unless told otherwise
    metrics      test results of stage 4 (for display / documentation)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

FORMAT = 1


def make_bundle(best_pt, calibration: dict, thresholds: dict, out_path, preprocess: dict,
                metrics: dict | None = None, default_decision: str = "balanced", note: str = "") -> Path:
    ck = torch.load(best_pt, map_location="cpu", weights_only=False)
    mcfg = ck["cfg"]["model"] if isinstance(ck.get("cfg"), dict) and "model" in ck["cfg"] else {}
    names = {k: v for k, v in thresholds.items() if isinstance(v, dict) and "threshold" in v}
    if default_decision not in names:
        raise ValueError(f"default_decision {default_decision!r} not in {sorted(names)}")
    bundle = {
        "format": FORMAT,
        "model": {"name": mcfg.get("name", "convnext_tiny"), "num_classes": 1},
        "state_dict": ck["model"],
        "preprocess": dict(preprocess),
        "calibration": {"method": "platt", "a": float(calibration["a"]), "b": float(calibration["b"])},
        "thresholds": names,
        "default_decision": default_decision,
        "metrics": metrics or {},
        "meta": {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "source_epoch": int(ck.get("epoch", -1)),
                 "note": note or "Research/demo only. Not for clinical use."},
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, out_path)
    side = {k: v for k, v in bundle.items() if k != "state_dict"}
    out_path.with_suffix(".json").write_text(json.dumps(side, indent=2, default=str))
    return out_path


def load_bundle(path, map_location="cpu") -> dict:
    b = torch.load(path, map_location=map_location, weights_only=False)
    if b.get("format") != FORMAT:
        raise ValueError(f"unsupported bundle format {b.get('format')!r} (expected {FORMAT})")
    return b


def build_model_from_bundle(b: dict):
    import timm
    net = timm.create_model(b["model"]["name"], pretrained=False, num_classes=b["model"].get("num_classes", 1))
    net.load_state_dict(b["state_dict"])
    return net.eval()
