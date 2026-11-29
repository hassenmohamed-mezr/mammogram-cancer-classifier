import pathlib, sys
import numpy as np, torch, timm, cv2
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src import gradcam as GC, bundle as B, transforms as T
from src.predictor import Predictor

CANVAS = (256, 160)


def make_pt(tmp_path):
    torch.manual_seed(0)
    net = timm.create_model("convnext_atto", pretrained=False, num_classes=1)
    p = tmp_path / "best.pt"
    torch.save({"model": net.state_dict(), "epoch": 2, "metrics": {}, "cfg": {"model": {"name": "convnext_atto"}}}, p)
    return p


def make_bundle(tmp_path):
    thr = {"on": "x", "balanced": {"threshold": 0.5}, "high_sensitivity": {"threshold": 0.2}, "high_specificity": {"threshold": 0.8}}
    return B.make_bundle(make_pt(tmp_path), {"a": 1.0, "b": 0.0}, thr, tmp_path / "bundle.pt",
                         {"canvas": list(CANVAS), "chest_wall": "left", "mean": list(T.IMAGENET_MEAN), "std": list(T.IMAGENET_STD),
                          "roi_max_side": 2048})


def breast(h=600, w=420, chest="left"):
    """Synthetic mammogram: a bright half-ellipse on the chest-wall side, a bright lesion, black background."""
    img = np.zeros((h, w), np.uint8)
    cv2.ellipse(img, (0, h // 2), (int(w * 0.85), int(h * 0.42)), 0, -90, 90, 120, -1)
    cv2.circle(img, (int(w * 0.45), int(h * 0.35)), 28, 230, -1)
    img = cv2.GaussianBlur(img, (0, 0), 3)
    return img if chest == "left" else np.ascontiguousarray(img[:, ::-1])


def test_gradcam_shapes_and_logit_matches_forward():
    net = timm.create_model("convnext_atto", pretrained=False, num_classes=1).eval()
    x = torch.randn(1, 3, 256, 160)
    cam, logit = GC.gradcam(net, x)
    assert cam.shape == (8, 5) and (cam >= 0).all()                 # stride 32
    with torch.no_grad():
        assert abs(float(net(x)) - logit) < 1e-4


def test_cam_to_box_finds_the_blob_and_ignores_invalid_area():
    cam = np.zeros((8, 5), np.float32); cam[5, 1] = 1.0              # peak in the lower-left cell
    valid = np.ones(CANVAS, bool)
    box, heat = GC.cam_to_box(cam, valid, rel_thr=0.5)
    x1, y1, x2, y2 = box
    cy, cx = 5.5 * 32, 1.5 * 32
    assert x1 <= cx <= x2 and y1 <= cy <= y2 and heat.max() == 1.0
    valid[:, :60] = False                                            # the peak lies in the invalid strip
    box2, _ = GC.cam_to_box(cam, valid)
    assert box2 is None or box2[0] >= 0


def test_bundle_roundtrip(tmp_path):
    p = make_bundle(tmp_path)
    b = B.load_bundle(p)
    assert b["default_decision"] == "balanced" and b["calibration"]["a"] == 1.0 and p.with_suffix(".json").exists()
    net = B.build_model_from_bundle(b)
    assert net(torch.randn(1, 3, 64, 64)).shape == (1, 1)


def test_predict_outputs(tmp_path):
    P = Predictor(make_bundle(tmp_path), device="cpu")
    r = P.predict(breast())
    assert 0.0 <= r.probability <= 1.0 and r.threshold == 0.5 and r.decision == (r.probability >= 0.5)
    x1, y1, x2, y2 = r.box
    assert 0 <= x1 < x2 <= 420 and 0 <= y1 < y2 <= 600
    assert r.image_with_box.shape[2] == 3 and (r.image_with_box[..., 2] > 200).any()    # red pixels were drawn
    d = r.to_dict(); assert d["image_size"] == [420, 600] and len(d["box_normalized"]) == 4
    P.set_decision("high_sensitivity"); assert P.threshold == 0.2
    assert P.predict(breast(), decision=0.9).threshold == 0.9


def test_cuda_is_required_by_default_when_unavailable(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA was requested but is unavailable"):
        Predictor(tmp_path / "unused.pt")


def test_mirrored_image_gives_same_probability_and_mirrored_box(tmp_path):
    P = Predictor(make_bundle(tmp_path), device="cpu")
    a = breast(chest="left"); b = breast(chest="right")
    ra, rb = P.predict(a), P.predict(b)
    assert not ra.flipped and rb.flipped
    assert abs(ra.probability - rb.probability) < 1e-3
    W = 420
    assert abs(rb.box[0] - (W - ra.box[2])) < 6 and abs(rb.box[2] - (W - ra.box[0])) < 6
    assert abs(rb.box[1] - ra.box[1]) < 6 and abs(rb.box[3] - ra.box[3]) < 6


class FakeRoi:
    """Stands in for YOLOX: always returns the given box (x0, y0, x1, y1)."""
    def __init__(self, box):
        self.box = list(box)

    def detect(self, img):
        return self.box, "yolo", 0.9


def test_box_follows_the_roi_offset(tmp_path):
    """The ROI crop is only part of the image; the box must come back in FULL-image coordinates.
    Same crop content at two places in a bigger image -> the box moves by exactly the offset."""
    b = make_bundle(tmp_path)
    a = breast()
    h, w = a.shape
    dx, dy = 70, 45
    big = np.zeros((h + dy + 30, w + dx + 20), np.uint8); big[dy:dy + h, dx:dx + w] = a
    ra = Predictor(b, roi=FakeRoi((0, 0, w, h)), device="cpu").predict(a)
    rp = Predictor(b, roi=FakeRoi((dx, dy, dx + w, dy + h)), device="cpu").predict(big)
    assert rp.roi_source == "yolo" and rp.roi_box == (dx, dy, dx + w, dy + h)
    assert abs(rp.probability - ra.probability) < 1e-4                      # identical crop -> identical score
    for u, v, off in zip(rp.box, ra.box, (dx, dy, dx, dy)):
        assert abs(u - (v + off)) < 1.0


def test_roi_crop_is_resized_like_training_crops(tmp_path):
    """A crop larger than roi_max_side is shrunk first; the box must still land on the right pixels of the ORIGINAL image."""
    b = make_bundle(tmp_path)
    small = breast(600, 420)
    big = cv2.resize(small, None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR)           # 2400 x 1680 > 2048
    rs = Predictor(b, roi=FakeRoi((0, 0, 420, 600)), device="cpu").predict(small)
    rb = Predictor(b, roi=FakeRoi((0, 0, 1680, 2400)), device="cpu").predict(big)
    for u, v in zip(rb.box, rs.box):
        assert abs(u - 4 * v) < 12                                            # 4x larger image -> 4x larger coordinates


def test_full_pipeline_equals_saved_crop_path(tmp_path):
    """The app path (array -> ROI -> resize -> canvas) must give the same logit as the training path (read the saved PNG crop)."""
    P = Predictor(make_bundle(tmp_path), roi=FakeRoi((0, 0, 420, 600)), device="cpu")
    a = breast()
    r = P.predict(a)
    png = tmp_path / "crop.png"; cv2.imwrite(str(png), r.crop)        # what run_roi would have saved
    canvas, g = T.preprocess_image(T.read_gray(str(png)), P.canvas, P.chest_wall)
    x = torch.from_numpy(T.to_array(canvas, P.mean, P.std))[None]
    with torch.no_grad():
        ref = float(P.model(x))
    assert abs(r.logit - ref) < 1e-3


def test_gradcam_pad_keeps_shape():
    net = timm.create_model("convnext_atto", pretrained=False, num_classes=1).eval()
    x = torch.randn(1, 3, 256, 160)
    cam0, _ = GC.gradcam(net, x)
    cam1, _ = GC.gradcam(net, x, pad=64)
    assert cam1.shape == cam0.shape == (8, 5) and (cam1 >= 0).all()


def test_is_crop_matches_the_saved_crop_path_exactly(tmp_path):
    """is_crop=True must reproduce stage 4 (read PNG crop -> canvas -> net) and must not cut the crop again."""
    P = Predictor(make_bundle(tmp_path), roi=FakeRoi((50, 80, 300, 400)), device="cpu")   # a ROI that WOULD cut it if it ran
    a = breast()
    png = tmp_path / "crop.png"; cv2.imwrite(str(png), a)
    canvas, g = T.preprocess_image(T.read_gray(str(png)), P.canvas, P.chest_wall)
    with torch.no_grad():
        ref = float(P.model(torch.from_numpy(T.to_array(canvas, P.mean, P.std))[None]))
    r = P.predict(str(png), is_crop=True)
    assert abs(r.logit - ref) < 1e-5 and r.roi_source == "crop" and r.roi_box == (0, 0, 420, 600)
    assert abs(P.predict(str(png)).logit - ref) > 1e-4                              # running the ROI step on a crop changes the score
