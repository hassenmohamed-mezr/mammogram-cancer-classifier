"""HIMDAL mammography service (thin wrapper over src.infer.predict_mammogram).

    uvicorn api.mammo_api:app --host 127.0.0.1 --port 8000      # then open http://127.0.0.1:8000

Env: HIMDAL_BUNDLE, HIMDAL_WINNER, HIMDAL_YOLOX, HIMDAL_DEVICE, HIMDAL_DECISION (see src/infer.py).
POST /api/mammo/analyze  multipart: file (.dcm/.png/.jpg), decision (optional)
GET  /api/health
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

from src.infer import load_predictor, predict_mammogram

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {".dcm", ".dicom", ".png", ".jpg", ".jpeg"}
MAX_BYTES = 300 * 2**20
DISCLAIMER = ("Research/demo only. The score is a model output, not a diagnosis. "
              "The box shows where the model looked; it is not a verified lesion location.")
STATE: dict = {}


@asynccontextmanager
async def lifespan(app):
    P = load_predictor()
    STATE["P"] = P
    STATE["roi"] = "yolox" if P.roi is not None else "otsu_fallback"
    print(f"ready | device {P.device} | roi {STATE['roi']} | default decision {P.default_decision}")
    yield
    STATE.clear()


app = FastAPI(title="HIMDAL mammography", lifespan=lifespan)


def _thresholds(P):
    return {k: v["threshold"] for k, v in P.bundle["thresholds"].items()}


@app.get("/api/health")
def health():
    P = STATE.get("P")
    if P is None:
        raise HTTPException(503, "model not loaded")
    return {"ok": True, "device": str(P.device), "roi": STATE["roi"],
            "default_decision": P.default_decision, "thresholds": _thresholds(P)}


@app.post("/api/mammo/analyze")
def analyze(file: UploadFile = File(...), decision: str | None = Form(None)):
    P = STATE.get("P")
    if P is None:
        raise HTTPException(503, "model not loaded")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(400, f"unsupported file type {suffix!r}; send .dcm, .png or .jpg")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "file too large")
    try:
        out = predict_mammogram(data, decision=decision, return_images=True, predictor=P)
        out.pop("image_with_box_png_b64", None)                  # the UI draws the box itself from box_normalized
        out["preview"] = out.pop("preview_jpeg_b64")
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    out.update(ok=True, roi_used=STATE["roi"], thresholds=_thresholds(P),
               model_metrics=P.bundle.get("metrics", {}), disclaimer=DISCLAIMER)
    return out


if (ROOT / "web").is_dir():
    app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
