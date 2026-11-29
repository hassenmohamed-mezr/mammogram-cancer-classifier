import cv2
import numpy as np
import pytest

from src import transforms as T


def fake_breast(h=900, w=500, chest_wall="left", seed=0):
    """Half-ellipse of tissue attached to one vertical edge, black background elsewhere."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w), np.uint8)
    cv2.ellipse(img, (0, h // 2), (int(w * 0.95), int(h * 0.48)), 0, -90, 90, 150, -1)
    img = np.where(img > 0, np.clip(img + rng.integers(-30, 30, img.shape), 20, 255), 0).astype(np.uint8)
    return img if chest_wall == "left" else np.ascontiguousarray(img[:, ::-1])


@pytest.mark.parametrize("side", ["left", "right"])
def test_chest_wall_side(side):
    assert T.chest_wall_side(fake_breast(chest_wall=side)) == side


def test_canvas_shape_and_padding_side():
    for hw in [(2048, 900), (1500, 1500), (800, 1600)]:
        img = np.full(hw, 120, np.uint8)
        c, g = T.preprocess_image(img, (1024, 640), "left")
        assert c.shape == (1024, 640) and c.dtype == np.uint8
        assert g.x0 == 0 and g.y0 == 0                      # anchored top-left
        assert g.new_h <= 1024 and g.new_w <= 640
        assert (c[g.new_h:, :] == 0).all() and (c[:, g.new_w:] == 0).all()


def test_both_orientations_give_the_same_canvas():
    a = fake_breast(chest_wall="left")
    b = fake_breast(chest_wall="right")
    ca, ga = T.preprocess_image(a, (512, 320))
    cb, gb = T.preprocess_image(b, (512, 320))
    assert not ga.flipped and gb.flipped
    assert np.array_equal(ca, cb)


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("hw", [(2048, 900), (1000, 1400)])
def test_box_round_trip(side, hw):
    """A box drawn on the canvas must map back onto the same spot of the ORIGINAL image."""
    h, w = hw
    img = fake_breast(h, w, side)
    x1, y1, x2, y2 = int(w * .2), int(h * .3), int(w * .45), int(h * .5)     # marker in ORIGINAL coords
    img[y1:y2, x1:x2] = 255
    c, g = T.preprocess_image(img, (1024, 640))
    ys, xs = np.where(c == 255)
    box_canvas = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    bx1, by1, bx2, by2 = T.box_to_original(box_canvas, g)
    tol = 2.0 / g.scale
    assert abs(bx1 - x1) < tol and abs(bx2 - x2) < tol and abs(by1 - y1) < tol and abs(by2 - y2) < tol


def test_box_in_padding_is_clipped():
    img = np.full((2048, 600), 100, np.uint8)
    _, g = T.preprocess_image(img, (1024, 640))
    x1, y1, x2, y2 = T.box_to_original((0, 0, 640, 1024), g)
    assert 0 <= x1 <= x2 <= 600 and 0 <= y1 <= y2 <= 2048


def test_augment_properties():
    c, _ = T.preprocess_image(fake_breast(), (512, 320))
    cfg = {"p": 1.0}
    a1 = T.augment(c, np.random.default_rng(1), cfg)
    a2 = T.augment(c, np.random.default_rng(1), cfg)
    a3 = T.augment(c, np.random.default_rng(2), cfg)
    assert a1.shape == c.shape and a1.dtype == np.uint8
    assert np.array_equal(a1, a2) and not np.array_equal(a1, a3)
    assert (T.augment(c, np.random.default_rng(0), {"p": 0.0}) == c).all()
    assert a1[c == 0].mean() < 5                            # black stays black


def test_to_array():
    c = np.full((64, 40), 255, np.uint8)
    x = T.to_array(c)
    assert x.shape == (3, 64, 40) and x.dtype == np.float32
    assert np.allclose(x[0], (1 - 0.485) / 0.229, atol=1e-5)
