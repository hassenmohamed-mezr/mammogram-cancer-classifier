"""Training loop: one GPU, mixed precision (fp16), gradient accumulation.

    fit(cfg, model, loaders, pos_weight, run_dir)
        per epoch: train -> predict on val -> weighted metrics -> keep best.pt (by cfg.train.select_metric)
                   -> write history.csv and last.pt (resumable) -> early stopping.

Run folder (cfg.train.out_dir / <timestamp>_<model>):  config.yaml, history.csv, best.pt, last.pt
"""
from __future__ import annotations

import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

from . import metrics as M


# --------------------------------------------------------------------------------------- helpers
def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def new_run_dir(base, model_name: str) -> Path:
    d = Path(base) / f"{time.strftime('%Y%m%d-%H%M%S')}_{model_name}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def make_optimizer(model, lr: float, weight_decay: float):
    """AdamW; no weight decay on biases / norm / layer-scale parameters (1-D tensors)."""
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if p.ndim <= 1 or n.endswith(".bias") else decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}], lr=lr)


def smoke_subsets(datasets: dict, n: int = 64, seed: int = 0) -> dict:
    """Tiny subsets (about a quarter positives) so the whole pipeline can be tested in a few minutes."""
    from torch.utils.data import Subset
    rng = np.random.default_rng(seed)
    out = {}
    for split, ds in datasets.items():
        y = ds.labels
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        k = min(len(pos), n // 4)
        idx = np.concatenate([rng.choice(pos, k, replace=False), rng.choice(neg, min(len(neg), n - k), replace=False)])
        rng.shuffle(idx)
        out[split] = Subset(ds, idx.tolist())
    return out


def _np(x):
    return x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)


def _to_device(batch, device):
    x = batch["image"].to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
    y = batch["label"].to(device, non_blocking=True).float()
    return x, y


# ------------------------------------------------------------------------------------ prediction
@torch.no_grad()
def predict(model, loader, device, amp: bool = True) -> dict:
    """Logits for a whole loader (no shuffling). Returns numpy arrays: image_id, label, logit, weight."""
    model.eval()
    use_amp = amp and device.type == "cuda"
    rec = {"image_id": [], "label": [], "logit": [], "weight": []}
    for b in loader:
        x = b["image"].to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logit = model(x)
        rec["logit"].append(_np(logit.float()).reshape(-1))
        rec["label"].append(_np(b["label"]).reshape(-1))
        rec["image_id"].append(_np(b["image_id"]).reshape(-1))
        rec["weight"].append(_np(b["eval_weight"]).reshape(-1))
    return {k: np.concatenate(v) for k, v in rec.items()}


def evaluate(model, loader, device, amp: bool = True):
    """predict() + weighted metrics. Returns (metrics dict, predictions dict)."""
    pr = predict(model, loader, device, amp)
    return M.classification_metrics(pr["label"], pr["logit"], pr["weight"]), pr


# ---------------------------------------------------------------------------------------- training
def train_epoch(model, loader, opt, scaler, loss_fn, device, T: dict, state: dict, epoch: int) -> float:
    model.train()
    accum, use_amp = T["accum_steps"], T["amp"] and device.type == "cuda"
    steps = len(loader) // accum
    if steps == 0:
        raise ValueError(f"train loader has {len(loader)} batches but accum_steps={accum}: use a smaller accum_steps or batch")
    it, run, t0 = iter(loader), 0.0, time.time()
    opt.zero_grad(set_to_none=True)
    for s in range(steps):
        lr = M.lr_at(state["step"], state["total"], state["warmup"], T["lr"], T["min_lr"])
        for g in opt.param_groups:
            g["lr"] = lr
        step_loss = 0.0
        for _ in range(accum):
            x, y = _to_device(next(it), device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logit = model(x).reshape(-1)
            loss = loss_fn(logit.float(), y) / accum
            scaler.scale(loss).backward()
            step_loss += float(loss.detach())
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), T["grad_clip"])
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        state["step"] += 1
        if not math.isfinite(step_loss):
            raise FloatingPointError(f"loss became {step_loss} at epoch {epoch} step {s + 1}: lower train.lr and retry")
        run += step_loss
        if (s + 1) % T["log_every"] == 0 or s + 1 == steps:
            ips = (s + 1) * accum * loader.batch_size / (time.time() - t0)
            print(f"  epoch {epoch} step {s + 1}/{steps} | loss {run / (s + 1):.4f} | lr {lr:.2e} | {ips:.1f} img/s", flush=True)
    return run / steps


def fit(cfg: dict, model, loaders: dict, pos_weight: float, run_dir, resume: bool = False) -> dict:
    """Train with early stopping. Returns {'history': DataFrame, 'best': {...}, 'run_dir': Path}."""
    T = cfg["train"]
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("device:", device, "|", torch.cuda.get_device_name(0) if device.type == "cuda" else "no GPU (this will be very slow)")
    seed_everything(cfg["seed"])
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    model.to(device).to(memory_format=torch.channels_last)
    balanced_by_sampler = cfg["loader"]["balance"] == "sampler"
    pw = pos_weight if (T["loss_balance"] == "pos_weight" and not balanced_by_sampler) else 1.0
    print(f"loss: BCEWithLogits, pos_weight={pw:.3f} | sampler balance: {balanced_by_sampler}")
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], device=device))
    opt = make_optimizer(model, T["lr"], T["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=T["amp"] and device.type == "cuda")

    spe = len(loaders["train"]) // T["accum_steps"]
    state = {"step": 0, "total": spe * T["epochs"], "warmup": spe * T["warmup_epochs"]}
    history, best, bad, start = [], {"score": -1.0, "epoch": 0}, 0, 1
    print(f"{spe} optimiser steps per epoch (batch {loaders['train'].batch_size} x accum {T['accum_steps']}), "
          f"{T['epochs']} epochs, warmup {T['warmup_epochs']}")

    if resume and (run_dir / "last.pt").exists():
        ck = torch.load(run_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        state, history, best, bad, start = ck["state"], ck["history"], ck["best"], ck["bad"], ck["epoch"] + 1
        print(f"resumed after epoch {ck['epoch']} (best {best['score']:.4f} at epoch {best['epoch']})")

    for epoch in range(start, T["epochs"] + 1):
        t0 = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        tr_loss = train_epoch(model, loaders["train"], opt, scaler, loss_fn, device, T, state, epoch)
        m, _ = evaluate(model, loaders["val"], device, T["amp"])
        row = {"epoch": epoch, "train_loss": tr_loss, **{f"val_{k}": v for k, v in m.items()},
               "minutes": (time.time() - t0) / 60,
               "gpu_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0}
        history.append(row)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

        score = m[T["select_metric"]]
        score = score if math.isfinite(score) else -1.0
        improved = score > best["score"]
        if improved:
            best, bad = {"score": score, "epoch": epoch, "metrics": m}, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "metrics": m, "cfg": cfg}, run_dir / "best.pt")
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "state": state, "history": history, "best": best, "bad": bad, "epoch": epoch}, run_dir / "last.pt")
        tag = "* best" if improved else "no gain %d/%d" % (bad, T["patience"])
        print(f"epoch {epoch}/{T['epochs']} | train loss {tr_loss:.4f} | val auc_w {m['auc_w']:.4f} prauc_w {m['prauc_w']:.4f} "
              f"(auc {m['auc']:.4f}) | {row['minutes']:.1f} min | gpu {row['gpu_gb']:.1f} GB | {tag}", flush=True)
        if bad >= T["patience"]:
            print("early stopping")
            break
    return {"history": pd.DataFrame(history), "best": best, "run_dir": run_dir}
