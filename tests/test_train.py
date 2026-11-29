"""End-to-end check of the training loop on a tiny synthetic problem (CPU, no pretrained weights)."""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from src import dataset as D, model as MD, train as TR


def make_split(n, seed, size=(64, 48)):
    """Positives have a bright blob on the left; negatives are noise. Easy, so the loss must fall."""
    rng = np.random.default_rng(seed)
    y = np.array([i % 4 == 0 for i in range(n)]).astype(int)
    arr = rng.integers(0, 60, (n, *size), dtype=np.uint8)
    for i in np.where(y == 1)[0]:
        arr[i, 20:40, 5:25] = 230
    df = pd.DataFrame({"image_id": np.arange(n) + seed * 1000, "patient_id": np.arange(n), "cancer": y,
                       "eval_weight": np.where(y == 1, 1.0, 2.0), "split": "x"})
    meta = df[["image_id"]].copy()
    return df, arr, meta


def cfg(tmp_path, epochs=3):
    return {"seed": 0,
            "loader": {"balance": "none"},
            "model": {"name": "convnext_atto", "pretrained": False, "drop_path": 0.0},
            "train": {"epochs": epochs, "lr": 2e-3, "min_lr": 1e-5, "weight_decay": 0.01, "warmup_epochs": 1,
                      "accum_steps": 2, "grad_clip": 1.0, "amp": True, "loss_balance": "pos_weight",
                      "select_metric": "prauc_w", "patience": 5, "log_every": 1}}


def loaders():
    out = {}
    for split, n, seed in (("train", 64, 1), ("val", 40, 2)):
        df, arr, meta = make_split(n, seed)
        ds = D.MammoDataset(df, arr, meta, train=(split == "train"), aug={"p": 0.5})
        out[split] = D.make_loaders({split: ds}, batch_size=8, workers=0, eval_batch_size=8)[split]
    return out


def test_fit_runs_learns_and_saves(tmp_path):
    c = cfg(tmp_path)
    net = MD.build_model(c["model"])
    res = TR.fit(c, net, loaders(), pos_weight=3.0, run_dir=tmp_path / "run")
    h = res["history"]
    assert len(h) == 3 and np.isfinite(h["train_loss"]).all()
    assert h["train_loss"].iloc[-1] < h["train_loss"].iloc[0]          # it learns
    assert h["val_auc"].max() > 0.9                                    # the blob is easy to find
    for f in ("best.pt", "last.pt", "history.csv", "config.yaml"):
        assert (tmp_path / "run" / f).exists()
    assert res["best"]["epoch"] >= 1


def test_best_checkpoint_round_trip_and_resume(tmp_path):
    c = cfg(tmp_path, epochs=2)
    net = MD.build_model(c["model"])
    run = tmp_path / "run"
    TR.fit(c, net, loaders(), 3.0, run)
    # best.pt reloads into a fresh model and reproduces the stored val metric
    net2 = MD.build_model(c["model"])
    ck = MD.load_weights(net2, run / "best.pt")
    m, _ = TR.evaluate(net2.eval(), loaders()["val"], torch.device("cpu"), amp=False)
    assert abs(m["prauc_w"] - ck["metrics"]["prauc_w"]) < 1e-4
    # resume: continues from epoch 3 instead of restarting
    c["train"]["epochs"] = 3
    res = TR.fit(c, MD.build_model(c["model"]), loaders(), 3.0, run, resume=True)
    assert list(res["history"]["epoch"]) == [1, 2, 3]


def test_smoke_subsets_keep_both_classes():
    df, arr, meta = make_split(200, 3)
    ds = D.MammoDataset(df, arr, meta)
    sub = TR.smoke_subsets({"train": ds}, n=32)["train"]
    ys = [int(ds.labels[i]) for i in sub.indices]
    assert len(ys) == 32 and 0 < sum(ys) <= 8


def test_sampler_turns_off_pos_weight(tmp_path, capsys):
    c = cfg(tmp_path, epochs=1)
    c["loader"]["balance"] = "sampler"
    TR.fit(c, MD.build_model(c["model"]), loaders(), 3.0, tmp_path / "r")
    assert "pos_weight=1.000" in capsys.readouterr().out


def test_optimizer_has_no_decay_on_norms():
    net = MD.build_model({"name": "convnext_atto", "pretrained": False})
    opt = TR.make_optimizer(net, 1e-3, 0.05)
    assert opt.param_groups[0]["weight_decay"] == 0.05 and opt.param_groups[1]["weight_decay"] == 0.0
    assert all(p.ndim > 1 for p in opt.param_groups[0]["params"])
