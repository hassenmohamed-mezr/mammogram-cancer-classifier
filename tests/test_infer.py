import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import test_predictor as tp                                       # fake-bundle helpers
from src.infer import load_predictor, predict_mammogram

KEYS = {"probability", "logit", "decision", "threshold", "threshold_name", "box", "box_normalized", "image_size",
        "roi_box", "roi_source", "roi_conf", "flipped", "timings"}


@pytest.fixture()
def P(tmp_path):
    return load_predictor(str(tp.make_bundle(tmp_path)), force=True)


def test_schema_and_json(P):
    r = predict_mammogram(tp.breast(), predictor=P)
    assert set(r) == KEYS
    json.dumps(r)
    assert 0 <= r["probability"] <= 1 and r["threshold_name"] == P.bundle["default_decision"]
    assert P.cam_pad == 0


def test_yolo_source_is_exposed_as_yolox():
    class Result:
        def to_dict(self):
            return {"roi_source": "yolo"}

    class FakePredictor:
        default_decision = "balanced"
        bundle = {"default_decision": "balanced", "thresholds": {"balanced": {"threshold": 0.5}}}

        def set_decision(self, decision):
            pass

        def _load(self, source):
            return source

        def predict(self, data, draw=False):
            return Result()

    result = predict_mammogram(tp.breast(), predictor=FakePredictor())
    assert result["roi_source"] == "yolox"


def test_decision_switch_and_default_returns(P):
    img = tp.breast()
    assert predict_mammogram(img, decision="high_sensitivity", predictor=P)["threshold_name"] == "high_sensitivity"
    c = predict_mammogram(img, decision=0.9, predictor=P)
    assert c["threshold_name"] == "custom" and c["threshold"] == 0.9
    assert predict_mammogram(img, predictor=P)["threshold_name"] == P.bundle["default_decision"]


def test_inputs_path_bytes_array_agree(P, tmp_path):
    img = tp.breast()
    cv2.imwrite(str(tmp_path / "a.png"), img)
    ok, png = cv2.imencode(".png", img)
    a = predict_mammogram(str(tmp_path / "a.png"), predictor=P)
    b = predict_mammogram(png.tobytes(), predictor=P)
    assert a["probability"] == pytest.approx(b["probability"], abs=1e-5)
    assert a["image_size"] == b["image_size"] == [420, 600]


def test_return_images(P):
    r = predict_mammogram(tp.breast(), return_images=True, predictor=P)
    assert r["preview_jpeg_b64"].startswith("data:image/jpeg;base64,") and len(r["image_with_box_png_b64"]) > 100
    json.dumps(r)


def test_errors(P, tmp_path):
    for bad in (b"not an image", tmp_path / "missing.dcm", 123):
        with pytest.raises(ValueError):
            predict_mammogram(bad, predictor=P)
    with pytest.raises(ValueError):
        predict_mammogram(tp.breast(), decision="nope", predictor=P)
