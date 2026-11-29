import cv2
import numpy as np
import pandas as pd
import pytest

from src import dataset as D
from tests.test_transforms import fake_breast


@pytest.fixture()
def fake_root(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for k in range(30):
        split = "train" if k < 18 else ("val" if k < 24 else "test")
        cancer = int(k % 5 == 0)
        iid = 1000 + k
        img = fake_breast(int(rng.integers(900, 1300)), int(rng.integers(400, 800)), "left" if k % 2 else "right", seed=k)
        flags = ""
        if k in (3, 20):                                    # two "black" images
            img = np.zeros_like(img)
            flags = "too_dark,mostly_background"
        d = tmp_path / split / f"class_{cancer}"
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / f"{iid}.png"), img)
        rows.append(dict(image_id=iid, patient_id=k // 2, split=split, cancer=cancer, eval_weight=1.0,
                         path=str(d / f"{iid}.png"), use=True, flags=flags))
    pd.DataFrame(rows).to_csv(tmp_path / "manifest.csv", index=False)
    return tmp_path


def test_black_images_are_dropped(fake_root):
    df = D.load_manifest(fake_root / "manifest.csv", verbose=False)
    assert len(df) == 28 and not {1003, 1020} & set(df["image_id"])


def test_rebase_root(fake_root):
    df = D.load_manifest(fake_root / "manifest.csv", roi_root=fake_root, verbose=False)
    assert all(pd.io.common.file_exists(p) for p in df["path"])


def test_cache_build_reuse_and_dataset(fake_root):
    df = D.load_manifest(fake_root / "manifest.csv", verbose=False)
    caches = D.build_cache(df, (128, 80), "left", fake_root / "cache", workers=2, verbose=False)
    assert set(caches) == {"train", "val", "test"}
    arr, meta = caches["train"]
    assert arr.shape[1:] == (128, 80) and len(meta) == arr.shape[0] == (df["split"] == "train").sum()
    # second call must reuse, not rebuild
    mt = (fake_root / "cache" / "128x80_left" / "train.npy").stat().st_mtime_ns
    D.build_cache(df, (128, 80), "left", fake_root / "cache", workers=2, verbose=False)
    assert (fake_root / "cache" / "128x80_left" / "train.npy").stat().st_mtime_ns == mt

    sets = D.make_datasets(df, caches, aug={"p": 1.0}, seed=1)
    tr, va = sets["train"], sets["val"]
    item = va[0]
    assert tuple(item["image"].shape) == (3, 128, 80) and float(item["label"]) in (0.0, 1.0)
    assert np.array_equal(np.asarray(va[0]["image"]), np.asarray(va[0]["image"]))      # eval is deterministic
    assert not np.array_equal(np.asarray(tr[0]["image"]), np.asarray(tr[0]["image"]))   # train: new draw each call
    g = tr.geometry(0)
    assert set(D.GEOM_COLS) <= set(g) and g["canvas_h"] == 128


def test_cache_rebuilds_when_ids_change(fake_root):
    df = D.load_manifest(fake_root / "manifest.csv", verbose=False)
    D.build_cache(df, (96, 64), "left", fake_root / "cache", workers=2, verbose=False)
    df2 = df[df["image_id"] != 1000].reset_index(drop=True)
    arr, meta = D.build_cache(df2, (96, 64), "left", fake_root / "cache", workers=2, verbose=False)["train"]
    assert arr.shape[0] == (df2["split"] == "train").sum() and 1000 not in set(meta["image_id"])


def test_pos_weight(fake_root):
    df = D.load_manifest(fake_root / "manifest.csv", verbose=False)
    y = df[df["split"] == "train"]["cancer"]
    assert abs(D.pos_weight(df) - (y == 0).sum() / (y == 1).sum()) < 1e-9
