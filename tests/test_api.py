import os, sys, pathlib, io
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import numpy as np, cv2
from fastapi.testclient import TestClient


def test_api(tmp_path):
    import test_predictor as tp
    os.environ["HIMDAL_BUNDLE"] = str(tp.make_bundle(tmp_path))
    from src import infer; infer._STATE["predictor"] = None
    os.environ.pop("HIMDAL_WINNER", None)
    from api import mammo_api
    img = tp.breast()
    ok, png = cv2.imencode(".png", img)
    with TestClient(mammo_api.app) as c:
        h = c.get("/api/health").json()
        yolo_ready = ((mammo_api.ROOT / "external" / "kaggle_rsna_breast_cancer").is_dir()
                      and (mammo_api.ROOT / "external" / "yolox_nano_416_roi_torch.pth").is_file())
        expected_roi = "yolox" if yolo_ready else "otsu_fallback"
        assert h["ok"] and h["roi"] == expected_roi and "balanced" in h["thresholds"]
        r = c.post("/api/mammo/analyze", files={"file": ("a.png", png.tobytes(), "image/png")}, data={"decision": "high_sensitivity"})
        assert r.status_code == 200, r.text
        j = r.json()
        assert 0 <= j["probability"] <= 1 and j["threshold_name"] == "high_sensitivity" and len(j["box_normalized"]) == 4
        assert j["preview"].startswith("data:image/jpeg;base64,") and j["image_size"] == [420, 600]
        assert all(0 <= v <= 1 for v in j["box_normalized"])
        r2 = c.post("/api/mammo/analyze", files={"file": ("a.png", png.tobytes(), "image/png")}, data={"decision": "0.9"})
        assert r2.json()["threshold"] == 0.9 and r2.json()["decision"] is False or r2.json()["probability"] >= 0.9
        r3 = c.post("/api/mammo/analyze", files={"file": ("a.png", png.tobytes(), "image/png")})
        assert r3.json()["threshold_name"] == "balanced"                       # default comes back after a custom request
        assert c.post("/api/mammo/analyze", files={"file": ("a.txt", b"hello", "text/plain")}).status_code == 400
        assert c.post("/api/mammo/analyze", files={"file": ("a.png", b"not an image", "image/png")}).status_code == 422
