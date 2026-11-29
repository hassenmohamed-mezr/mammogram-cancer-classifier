"""Stage 2 - manifest loading, preprocessing cache and the PyTorch Dataset.

Flow
    manifest.csv (stage 1) --load_manifest()--> DataFrame (black images dropped)
                           --build_cache()----> cache/<H>x<W>_<side>/{split}.npy + {split}_meta.csv
                           --MammoDataset-----> (3, H, W) float tensor + label + ids
Reading the original 2048 px PNGs every epoch is slow, so each image is oriented, resized and padded
ONCE (src/transforms.py::preprocess_image) and stored as uint8 in a memory-mapped array.
"""
from __future__ import annotations

import glob
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import transforms as T

try:
    import torch
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
except ImportError:          # preprocessing and the cache still work without torch
    torch = None

    class Dataset:           # type: ignore
        pass

SPLITS = ["train", "val", "test"]
GEOM_COLS = ["orig_h", "orig_w", "flipped", "scale", "new_h", "new_w", "x0", "y0", "canvas_h", "canvas_w"]


# ------------------------------------------------------------------------------ manifest
def find_manifest(hint: str | None = None) -> Path:
    """manifest.csv written by stage 1: explicit path, else /kaggle/working/eda, ./eda_out, /kaggle/input."""
    cands = [hint] if hint else []
    cands += ["/kaggle/working/eda/manifest.csv", "eda_out/manifest.csv", "../eda_out/manifest.csv"]
    cands += glob.glob("/kaggle/input/**/manifest.csv", recursive=True)
    for c in cands:
        if c and Path(c).is_file():
            return Path(c)
    raise FileNotFoundError("manifest.csv not found - set data.manifest in configs/default.yaml")


def load_manifest(path, drop_flags=("too_dark", "mostly_background"), roi_root=None, verbose=True) -> pd.DataFrame:
    """Read the stage-1 manifest and remove the images that must never be used.

    Images carrying any flag in `drop_flags` (the completely black ones) are dropped here, so they
    cannot reach the cache, the loaders or any metric. If `roi_root` is given, image paths are rebuilt
    from it (use this when the dataset is mounted somewhere else).
    """
    df = pd.read_csv(path)
    need = ["image_id", "patient_id", "split", "cancer", "path"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"manifest is missing columns {miss}")
    df["flags"] = df["flags"].fillna("") if "flags" in df.columns else ""
    if "eval_weight" not in df.columns:
        df["eval_weight"] = 1.0
    if roi_root:
        r = Path(roi_root)
        df["path"] = [str(r / s / f"class_{c}" / f"{i}.png") for s, c, i in zip(df["split"], df["cancer"], df["image_id"])]

    drop = set(drop_flags)
    bad = df["flags"].apply(lambda f: bool(drop & set(f.split(","))))
    if "use" in df.columns:
        bad |= ~df["use"].astype(bool)
    dropped, df = df[bad], df[~bad].reset_index(drop=True)
    if verbose:
        print(f"manifest: {len(dropped) + len(df)} images -> dropped {len(dropped)} "
              f"({int(dropped['cancer'].sum())} positive), kept {len(df)}")
        print(class_table(df).to_string())
    return df


def class_table(df: pd.DataFrame) -> pd.DataFrame:
    t = pd.crosstab(df["split"], df["cancer"]).reindex([s for s in SPLITS if s in set(df["split"])])
    t.columns = [f"class_{c}" for c in t.columns]
    t["images"] = t.sum(axis=1)
    t["pos_rate"] = (t.get("class_1", 0) / t["images"]).round(4)
    return t


def pos_weight(df: pd.DataFrame) -> float:
    """neg/pos on the TRAIN split, for BCEWithLogitsLoss(pos_weight=...) (stage 3 decides whether to use it)."""
    y = df.loc[df["split"] == "train", "cancer"]
    return float((y == 0).sum() / max((y == 1).sum(), 1))


# --------------------------------------------------------------------------------- cache
def cache_key(canvas, chest_wall) -> str:
    return f"{canvas[0]}x{canvas[1]}_{chest_wall}"


def _process(args):
    i, path, canvas, chest_wall, arr = args
    img = T.read_gray(path)
    out, g = T.preprocess_image(img, canvas, chest_wall)
    arr[i] = out
    return i, g.as_dict()


def build_cache(df: pd.DataFrame, canvas=T.CANVAS, chest_wall="left", cache_dir="cache", workers=8, verbose=True):
    """Preprocess every image once. Returns {split: (uint8 memmap (N, H, W), meta DataFrame)}.

    meta has one row per image, in the same order as the array: image_id + the Geometry fields
    (flip, scale, padding, original size). A cache is reused only if its image ids match exactly.
    """
    root = Path(cache_dir) / cache_key(canvas, chest_wall)
    root.mkdir(parents=True, exist_ok=True)
    out = {}
    for split in [s for s in SPLITS if s in set(df["split"])]:
        d = df[df["split"] == split].reset_index(drop=True)
        npy, meta_p = root / f"{split}.npy", root / f"{split}_meta.csv"
        if npy.exists() and meta_p.exists():
            meta = pd.read_csv(meta_p)
            arr = np.load(npy, mmap_mode="r")
            if arr.shape[0] == len(d) and (meta["image_id"].values == d["image_id"].values).all():
                if verbose:
                    print(f"{split}: cache OK ({len(d)} images)")
                out[split] = (arr, meta)
                continue
            arr._mmap.close()
        if verbose:
            print(f"{split}: building cache for {len(d)} images ...")
        arr = np.lib.format.open_memmap(npy, mode="w+", dtype=np.uint8, shape=(len(d), *canvas))
        geoms = [None] * len(d)
        jobs = [(i, p, canvas, chest_wall, arr) for i, p in enumerate(d["path"])]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for n, (i, g) in enumerate(ex.map(_process, jobs), 1):
                geoms[i] = g
                if verbose and n % 1000 == 0:
                    print(f"  {n}/{len(d)}")
        arr.flush()
        meta = pd.concat([d[["image_id"]], pd.DataFrame(geoms)], axis=1)
        meta.to_csv(meta_p, index=False)
        out[split] = (np.load(npy, mmap_mode="r"), meta)
    return out


# ------------------------------------------------------------------------------ dataset
class MammoDataset(Dataset):
    """One image per item: {'image': (3,H,W) float32, 'label', 'image_id', 'patient_id', 'eval_weight', 'idx'}.

    train=True applies the augmentation (fresh random draw every call); otherwise the item is deterministic.
    """

    def __init__(self, df_split, arr, meta, train=False, aug=None, mean=T.IMAGENET_MEAN, std=T.IMAGENET_STD, seed=42):
        self.df = df_split.reset_index(drop=True)
        assert len(self.df) == arr.shape[0] == len(meta), "dataframe / cache mismatch"
        assert (self.df["image_id"].values == meta["image_id"].values).all(), "cache order differs from dataframe"
        self.arr, self.meta, self.train = arr, meta, train
        self.aug, self.mean, self.std, self.seed = aug or {}, mean, std, seed
        self.labels = self.df["cancer"].values.astype(np.float32)
        self._rng, self._pid = None, None      # one generator per process (each DataLoader worker has its own)

    def __len__(self):
        return len(self.df)

    def geometry(self, i) -> dict:
        """Geometry of image i (to map boxes back to the original image)."""
        return self.meta.iloc[i][GEOM_COLS].to_dict()

    def __getitem__(self, i):
        canvas = np.array(self.arr[i])                       # copy out of the memmap
        if self.train:
            pid = os.getpid()
            if self._rng is None or self._pid != pid:
                self._rng, self._pid = np.random.default_rng([self.seed, pid]), pid
            canvas = T.augment(canvas, self._rng, self.aug)      # a new draw on every call, so every epoch differs
        x = T.to_array(canvas, self.mean, self.std)
        r = self.df.iloc[i]
        tt = torch.from_numpy if torch is not None else (lambda a: a)
        return {"image": tt(x), "label": tt(np.array(self.labels[i], np.float32)),
                "image_id": int(r["image_id"]), "patient_id": int(r["patient_id"]),
                "eval_weight": float(r["eval_weight"]), "idx": i}


def make_datasets(df, caches, aug=None, mean=T.IMAGENET_MEAN, std=T.IMAGENET_STD, seed=42) -> dict:
    sets = {}
    for split, (arr, meta) in caches.items():
        d = df[df["split"] == split]
        sets[split] = MammoDataset(d, arr, meta, train=(split == "train"), aug=aug, mean=mean, std=std, seed=seed)
    return sets


def make_loaders(datasets: dict, batch_size=16, workers=4, balance="none", seed=42, eval_batch_size=None) -> dict:
    """DataLoaders. balance='sampler' draws train images with class-balanced probability;
    'none' just shuffles (use pos_weight() in the loss instead). val/test are never shuffled."""
    if torch is None:
        raise ImportError("torch is required for make_loaders")
    kw = dict(batch_size=batch_size, num_workers=workers, pin_memory=torch.cuda.is_available(),
              persistent_workers=workers > 0)
    ekw = {**kw, "batch_size": eval_batch_size or batch_size}      # no gradients in eval -> bigger batches fit
    loaders = {}
    for split, ds in datasets.items():
        if split == "train":
            if balance == "sampler":
                y = ds.labels
                w = np.where(y == 1, 0.5 / max(y.sum(), 1), 0.5 / max((y == 0).sum(), 1))
                gen = torch.Generator().manual_seed(seed)
                sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(ds), replacement=True, generator=gen)
                loaders[split] = DataLoader(ds, sampler=sampler, drop_last=True, **kw)
            else:
                loaders[split] = DataLoader(ds, shuffle=True, drop_last=True, **kw)
        else:
            loaders[split] = DataLoader(ds, shuffle=False, **ekw)
    return loaders
