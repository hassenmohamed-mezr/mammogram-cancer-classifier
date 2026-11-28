"""Stage 1 - explore and validate the ROI dataset (`roi_out`).

Input : the folder produced by the Kaggle ROI notebook
            roi_out/roi_results.csv
            roi_out/{train,val,test}/class_{0,1}/<image_id>.png
Output: a validated manifest (paths rebuilt, one row per image, flags attached),
        figures, and an `eda_report.json`.  Later stages read only the manifest.

Nothing here modifies the images.
"""
from __future__ import annotations

import glob
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS = ["train", "val", "test"]
REQUIRED_COLS = ["image_id", "patient_id", "cancer", "split"]
CATEGORICAL_COLS = ["view", "laterality", "density", "site_id", "machine_id", "source"]


# ----------------------------------------------------------------------------- load
def find_roi_root(hint: str | None = None, csv_name: str = "roi_results.csv") -> Path:
    """Return the folder that holds roi_results.csv (hint first, then a search)."""
    if hint and (Path(hint) / csv_name).is_file():
        return Path(hint)
    hits = []
    for base in ("/kaggle/input", "/kaggle/working", "."):
        hits += glob.glob(f"{base}/**/{csv_name}", recursive=True)
    hits = sorted({str(Path(h).parent) for h in hits})
    if not hits:
        raise FileNotFoundError(f"{csv_name} not found. Pass roi_root explicitly (the folder containing it).")
    if len(hits) > 1:
        print("Several candidates found, using the first:\n  " + "\n  ".join(hits))
    return Path(hits[0])


def load_manifest(root: str | Path, csv_name: str = "roi_results.csv") -> pd.DataFrame:
    """Read roi_results.csv, normalise types, rebuild image paths from split/class/image_id.

    The `roi_path` stored in the CSV points to /kaggle/working/... of the run that created it,
    so it is ignored and replaced by `path`.
    """
    root = Path(root)
    df = pd.read_csv(root / csv_name)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_name} is missing {missing}. Columns found: {list(df.columns)}")
    df["split"] = df["split"].astype(str).str.lower().str.strip()
    df["cancer"] = df["cancer"].astype(int)
    if "eval_weight" not in df.columns:
        df["eval_weight"] = 1.0
    df["eval_weight"] = df["eval_weight"].fillna(1.0).astype(float)
    df["path"] = [
        str(root / s / f"class_{c}" / f"{i}.png")
        for s, c, i in zip(df["split"], df["cancer"], df["image_id"])
    ]
    df["exists"] = [Path(p).is_file() for p in df["path"]]
    return df


# ------------------------------------------------------------------------ integrity
def check_integrity(df: pd.DataFrame) -> dict:
    """Hard checks. `ok` is False if any issue must be fixed before training."""
    issues = []
    n_dup = int(df["image_id"].duplicated().sum())
    if n_dup:
        issues.append(f"{n_dup} duplicated image_id")
    spl = df.groupby("patient_id")["split"].nunique()
    leaked = spl[spl > 1].index.tolist()
    if leaked:
        issues.append(f"{len(leaked)} patients appear in more than one split (leakage)")
    n_missing = int((~df["exists"]).sum())
    if n_missing:
        issues.append(f"{n_missing} image files not found on disk")
    bad_split = sorted(set(df["split"]) - set(SPLITS))
    if bad_split:
        issues.append(f"unknown split names: {bad_split}")
    bad_label = int((~df["cancer"].isin([0, 1])).sum())
    if bad_label:
        issues.append(f"{bad_label} labels outside {{0,1}}")
    n_na = {c: int(df[c].isna().sum()) for c in REQUIRED_COLS if df[c].isna().any()}
    if n_na:
        issues.append(f"NaN in required columns: {n_na}")
    return {
        "ok": not issues,
        "issues": issues,
        "n_images": len(df),
        "n_patients": int(df["patient_id"].nunique()),
        "leaked_patients": leaked[:20],
        "missing_files": df.loc[~df["exists"], "image_id"].astype(str).head(20).tolist(),
    }


# ---------------------------------------------------------------------------- tables
def split_table(df: pd.DataFrame) -> pd.DataFrame:
    """Images / patients / positives per split, raw and weighted (eval_weight) positive rate."""
    g = df.groupby("split").agg(images=("image_id", "size"),
                                patients=("patient_id", "nunique"),
                                positives=("cancer", "sum"))
    g["negatives"] = g["images"] - g["positives"]
    g["pos_rate"] = g["positives"] / g["images"]
    w = df.assign(wc=df["eval_weight"] * df["cancer"]).groupby("split").agg(
        wc=("wc", "sum"), w=("eval_weight", "sum"))
    g["pos_rate_weighted"] = w["wc"] / w["w"]
    return g.reindex([s for s in SPLITS if s in g.index])


def breakdown(df: pd.DataFrame, col: str, bins=None) -> pd.DataFrame:
    """Counts per value of `col` by split, plus its positive rate."""
    s = df[col]
    if bins is not None:
        s = pd.cut(s, bins=bins, right=False)
    s = s.astype(str).where(s.notna(), "NA")
    t = pd.crosstab(s, df["split"]).reindex(columns=SPLITS, fill_value=0)
    t["total"] = t.sum(axis=1)
    t["positives"] = df.groupby(s)["cancer"].sum()
    t["pos_rate"] = (t["positives"] / t["total"]).round(4)
    return t


def patient_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Images per patient, and how many positive images positive patients have."""
    p = df.groupby("patient_id").agg(split=("split", "first"), n_images=("image_id", "size"),
                                     n_pos=("cancer", "sum"))
    p["has_cancer"] = (p["n_pos"] > 0).astype(int)
    return p


# --------------------------------------------------------------------------- scanning
def _scan_one(path: str, down: int) -> dict:
    from PIL import Image
    try:
        with Image.open(path) as im:
            w, h = im.size
            g = im.convert("L")
            if down > 1:
                g = g.reduce(down)
            a = np.asarray(g, dtype=np.float32) / 255.0
        return {"h": h, "w": w, "mean": float(a.mean()), "std": float(a.std()),
                "black_frac": float((a <= 5 / 255).mean()), "p99": float(np.percentile(a, 99)),
                "error": ""}
    except Exception as e:  # corrupt / unreadable file
        return {"h": np.nan, "w": np.nan, "mean": np.nan, "std": np.nan,
                "black_frac": np.nan, "p99": np.nan, "error": repr(e)}


def scan_images(df: pd.DataFrame, n: int | None = None, seed: int = 42,
                workers: int = 8, down: int = 8) -> pd.DataFrame:
    """Read every image (or a random n) and return size + intensity stats, indexed like df."""
    sub = df[df["exists"]]
    if n is not None and n < len(sub):
        sub = sub.sample(n, random_state=seed)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(lambda p: _scan_one(p, down), sub["path"]))
    out = pd.DataFrame(rows, index=sub.index)
    out["aspect"] = out["h"] / out["w"]
    return out


def intensity_stats(scan: pd.DataFrame) -> dict:
    """Dataset-level mean/std (0..1) from the per-image stats (exact pooled std)."""
    s = scan.dropna(subset=["mean"])
    m = float(s["mean"].mean())
    var = float((s["std"] ** 2 + (s["mean"] - m) ** 2).mean())
    return {"mean": round(m, 4), "std": round(var ** 0.5, 4), "n_images": len(s)}


def find_outliers(df: pd.DataFrame, scan: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Rows that deserve a look. Returns df rows with a `flags` column (comma separated)."""
    c = {"min_side_px": 256, "aspect_range": [0.8, 3.0], "dark_mean": 0.03, "max_black_frac": 0.85}
    c.update(cfg or {})
    d = df.join(scan, how="left")
    masks = {
        "unreadable": d["error"].fillna("").ne(""),
        "missing_file": ~d["exists"],
        "small": d[["h", "w"]].min(axis=1) < c["min_side_px"],
        "odd_aspect": (d["aspect"] < c["aspect_range"][0]) | (d["aspect"] > c["aspect_range"][1]),
        "too_dark": d["mean"] < c["dark_mean"],
        "mostly_background": d["black_frac"] > c["max_black_frac"],
    }
    if "source" in d:
        masks["roi_fallback"] = d["source"].notna() & d["source"].ne("yolo")
    flag_df = pd.DataFrame(masks).fillna(False).astype(bool)
    d["flags"] = flag_df.apply(lambda r: ",".join(r.index[r.values]), axis=1)
    return d[d["flags"] != ""]


# ----------------------------------------------------------------------------- plots
def plot_overview(df: pd.DataFrame, scan: pd.DataFrame | None = None, save_to: str | None = None):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    t = pd.crosstab(df["split"], df["cancer"]).reindex(SPLITS)
    t.plot.bar(ax=ax[0, 0], rot=0, title="Images per split and class"); ax[0, 0].legend(["class 0", "class 1"])
    for col, a in (("view", ax[0, 1]), ("density", ax[0, 2]), ("site_id", ax[1, 0])):
        if col in df:
            b = breakdown(df, col)["pos_rate"]
            b.plot.bar(ax=a, rot=0, title=f"Positive rate by {col}", color="#39C6BC")
    if "source" in df:
        df["source"].value_counts().plot.bar(ax=ax[1, 1], rot=0, title="ROI source", color="#D8B86A")
    if scan is not None and scan["h"].notna().any():
        ax[1, 2].scatter(scan["w"], scan["h"], s=4, alpha=.35)
        ax[1, 2].set(title="Image size (px)", xlabel="width", ylabel="height")
    plt.tight_layout()
    if save_to:
        fig.savefig(save_to, dpi=120)
    return fig


def plot_intensity(df: pd.DataFrame, scan: pd.DataFrame, save_to: str | None = None):
    import matplotlib.pyplot as plt
    d = df.join(scan, how="inner")
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for k, g in d.groupby("cancer"):
        ax[0].hist(g["mean"], bins=40, alpha=.55, label=f"class {k}", density=True)
        ax[1].hist(g["aspect"].dropna(), bins=40, alpha=.55, label=f"class {k}", density=True)
        ax[2].hist(g["black_frac"], bins=40, alpha=.55, label=f"class {k}", density=True)
    for a, t in zip(ax, ("Mean intensity", "Aspect ratio (h/w)", "Black fraction")):
        a.set_title(t); a.legend()
    plt.tight_layout()
    if save_to:
        fig.savefig(save_to, dpi=120)
    return fig


def sample_grid(df: pd.DataFrame, n: int = 8, seed: int = 0, title_cols=("split", "cancer", "source"),
                max_side: int = 384, save_to: str | None = None):
    """Random n images from `df` in a grid (call it once per class / per flag)."""
    import matplotlib.pyplot as plt
    from PIL import Image
    d = df[df["exists"]].sample(min(n, len(df[df["exists"]])), random_state=seed)
    cols = 4
    rows = int(np.ceil(len(d) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 5 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, r) in zip(axes.ravel(), d.iterrows()):
        with Image.open(r["path"]) as im:
            im = im.convert("L"); im.thumbnail((max_side, max_side))
            ax.imshow(np.asarray(im), cmap="gray", vmin=0, vmax=255)
        ax.set_title(" | ".join(f"{c}={r[c]}" for c in title_cols if c in r.index), fontsize=9)
    plt.tight_layout()
    if save_to:
        fig.savefig(save_to, dpi=110)
    return fig


# ------------------------------------------------------------------------------ output
def make_manifest(df: pd.DataFrame, scan: pd.DataFrame, outliers: pd.DataFrame,
                  exclude_flags: tuple = ()) -> pd.DataFrame:
    """The file later stages read: one row per image, paths rebuilt, size stats, flags, `use`."""
    m = df.join(scan, how="left")
    m["flags"] = outliers["flags"].reindex(m.index).fillna("")
    bad = m["flags"].apply(lambda f: any(x in f.split(",") for x in exclude_flags)) if exclude_flags else False
    m["use"] = ~bad & m["exists"]
    keep = ["image_id", "patient_id", "split", "cancer", "eval_weight", "path", "use", "flags",
            "h", "w", "aspect", "mean", "std", "black_frac"]
    extra = [c for c in ("laterality", "view", "density", "age", "site_id", "machine_id", "BIRADS",
                         "biopsy", "invasive", "implant", "source", "conf", "box", "orig_h", "orig_w")
             if c in m.columns]
    return m[keep + extra].reset_index(drop=True)


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, (pd.DataFrame,)):
        return json.loads(o.to_json(orient="index"))
    return str(o)


def save_report(path: str | Path, **sections) -> None:
    Path(path).write_text(json.dumps(sections, indent=2, default=_jsonable))
