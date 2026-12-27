#!/usr/bin/env python3
"""
Week 02 - patient-disjoint splits + reproducible preprocessing pipeline
for the Cheng (Figshare) brain tumor .mat dataset.

What it does
  1. Reads the Week 01 manifest and groups all slices by patient.
  2. Makes patient-disjoint splits, stratified by tumor type:
       test  = ~15% of patients (held out, never used for fitting anything)
       the rest are dealt into 5 CV folds (slice counts balanced per class);
       default split: val = fold 0, train = folds 1-4.
  3. Builds a cache: per-slice robust intensity scaling, resize to SIZE x SIZE
     (bilinear for the image, nearest-neighbour for the mask).
  4. Fits dataset-level normalization (mean/std) on TRAINING slices only
     (also per CV fold, using only that fold's training patients).
  5. Provides paired augmentation: one set of random geometric parameters is
     applied to image AND mask; intensity changes touch the image only.
  6. Saves split manifests, before/after grids, augmentation grids and a
     verification report (leakage, alignment, reproducibility checks).

Usage
  python prepare_data.py --manifest audit_out/manifest.csv --out week2_out
  python prepare_data.py --manifest audit_out/manifest.csv --out week2_out --reuse-cache

Use later in training
  from prepare_data import SliceDataset, load_split
  rows, norm = load_split("week2_out", "train")
  ds = SliceDataset("week2_out", rows, norm, augment=True, seed=42)
  sample = ds[0]   # dict: image (1,H,W) float32, mask (1,H,W) float32, label, patient_id
"""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CLASS_TO_ID = {"meningioma": 0, "glioma": 1, "pituitary": 2}
CLASSES = list(CLASS_TO_ID)

AUG = dict(
    p_flip=0.5,                 # left-right flip
    p_affine=0.8, rot_deg=15.0, scale=(0.9, 1.1), shift_frac=0.04,
    p_gamma=0.3, gamma=(0.8, 1.25),
    p_contrast=0.3, contrast=(0.85, 1.15),
    p_noise=0.3, noise_sigma=(0.005, 0.03),
)


# ----------------------------------------------------------------------------- IO
def load_mat(path):
    """Return (image float32, mask bool) from a Cheng .mat file (v7.3 or older)."""
    try:
        import h5py
        with h5py.File(path, "r") as f:
            d = f["cjdata"]
            return np.array(d["image"]).T.astype(np.float32), np.array(d["tumorMask"]).T > 0
    except OSError:
        from scipy.io import loadmat
        d = loadmat(path, struct_as_record=False, squeeze_me=True)["cjdata"]
        return np.asarray(d.image, np.float32), np.asarray(d.tumorMask) > 0


def read_manifest(path):
    df = pd.read_csv(path, dtype={"patient_id": str})
    df = df[df["file_path"].str.lower().str.endswith(".mat")].copy()
    if "status" in df.columns:
        df = df[df["status"].isin(["usable"])]
    df["patient_id"] = df["patient_id"].fillna("").str.strip()
    if (df["patient_id"] == "").any():
        sys.exit("Some slices have no patient ID: patient-level splitting is not safe. Fix the manifest first.")

    def num(p):
        s = Path(str(p).replace("\\", "/")).stem
        return int(s) if s.isdigit() else 10 ** 9
    df["slice_no"] = df["file_path"].map(num)
    df = df.sort_values(["slice_no", "file_path"]).reset_index(drop=True)
    df["cache_index"] = np.arange(len(df))
    return df[["file_path", "patient_id", "tumor_type", "slice_no", "cache_index"]]


# ----------------------------------------------------------------------------- splits
def make_splits(df, seed=42, test_frac=0.15, n_folds=5):
    """Patient-level, class-stratified. Returns (slice_df_with_split, patient_df)."""
    rng = np.random.default_rng(seed)
    pat = (df.groupby("patient_id")
             .agg(tumor_type=("tumor_type", "first"), n_types=("tumor_type", "nunique"),
                  n_slices=("file_path", "size")).reset_index()
             .sort_values("patient_id").reset_index(drop=True))
    if (pat["n_types"] != 1).any():
        sys.exit("A patient has more than one tumor type; resolve this before splitting.")
    pat["split"] = ""
    pat["cv_fold"] = -1
    for cls in sorted(pat["tumor_type"].unique()):
        idx = pat.index[pat["tumor_type"] == cls].to_numpy()
        perm = rng.permutation(idx)
        n_test = max(1, int(round(test_frac * len(idx))))
        pat.loc[perm[:n_test], "split"] = "test"
        pool = perm[n_test:]
        tie = rng.random(len(pool))
        order = sorted(range(len(pool)), key=lambda k: (-int(pat.at[pool[k], "n_slices"]), tie[k]))
        load = np.zeros(n_folds, dtype=int)         # greedy: biggest patients first into emptiest fold
        for k in order:
            f = int(np.argmin(load))
            pat.at[pool[k], "cv_fold"] = f
            load[f] += int(pat.at[pool[k], "n_slices"])
    rest = pat["split"] == ""
    pat.loc[rest, "split"] = np.where(pat.loc[rest, "cv_fold"] == 0, "val", "train")
    out = df.merge(pat[["patient_id", "split", "cv_fold"]], on="patient_id", how="left")
    return out, pat


def split_hash(pat):
    s = "\n".join(f"{r.patient_id},{r.split},{r.cv_fold}" for r in pat.sort_values("patient_id").itertuples())
    return hashlib.sha1(s.encode()).hexdigest()


def check_authors_folds(df, cvind_path):
    """Is the dataset authors' own 5-fold index (cvind.mat) patient-disjoint?"""
    try:
        try:
            from scipy.io import loadmat
            m = loadmat(cvind_path)
            key = [k for k in m if not k.startswith("__")][0]
            v = np.asarray(m[key]).ravel()
        except NotImplementedError:
            import h5py
            with h5py.File(cvind_path, "r") as f:
                v = np.array(f[list(f.keys())[0]]).ravel()
        sn = df["slice_no"].to_numpy()
        ok = (sn >= 1) & (sn <= len(v))
        a = df[ok].assign(author_fold=v[sn[ok] - 1])
        per = a.groupby("patient_id")["author_fold"].nunique()
        mixed = int((per > 1).sum())
        mixed_slices = int(a["patient_id"].isin(per[per > 1].index).sum())
        return dict(available=True, patients=int(len(per)), patients_in_multiple_folds=mixed,
                    slices_of_those_patients=mixed_slices, slices_total=int(len(a)))
    except Exception as e:
        return dict(available=False, reason=f"{type(e).__name__}: {e}")


# ----------------------------------------------------------------------------- preprocessing
def robust_scale(img, p_low, p_high):
    lo, hi = np.percentile(img, [p_low, p_high])
    if hi <= lo:
        return np.zeros(img.shape, np.float32)
    return np.clip((img - lo) / (hi - lo), 0, 1).astype(np.float32)


def resize_pair(img01, mask, size):
    from PIL import Image
    if img01.shape != (size, size):
        img01 = np.asarray(Image.fromarray(img01.astype(np.float32)).resize((size, size), Image.BILINEAR), np.float32)
        mask = np.asarray(Image.fromarray(mask.astype(np.uint8)).resize((size, size), Image.NEAREST)) > 0
    return np.clip(img01, 0, 1), mask


def build_cache(df, cache_dir, size, p_low, p_high):
    cache_dir.mkdir(parents=True, exist_ok=True)
    n = len(df)
    imgs = np.lib.format.open_memmap(cache_dir / "images.npy", "w+", np.float16, (n, size, size))
    msks = np.lib.format.open_memmap(cache_dir / "masks.npy", "w+", np.uint8, (n, size, size))
    recs = []
    for i, r in enumerate(df.itertuples()):
        img, mask = load_mat(r.file_path)
        raw_min, raw_max, area0 = float(img.min()), float(img.max()), float(mask.mean())
        s, mask = resize_pair(robust_scale(img, p_low, p_high), mask, size)
        x16 = s.astype(np.float16)
        x = x16.astype(np.float64)
        imgs[i], msks[i] = x16, mask
        recs.append(dict(cache_index=r.cache_index, orig_h=img.shape[0], orig_w=img.shape[1],
                         raw_min=raw_min, raw_max=raw_max, mask_area_orig=area0,
                         mask_area_resized=float(mask.mean()), mask_empty_after_resize=bool(not mask.any()),
                         px_sum=float(x.sum()), px_sumsq=float((x * x).sum())))
        if (i + 1) % 500 == 0 or i + 1 == n:
            print(f"  cached {i + 1}/{n}", flush=True)
    imgs.flush(); msks.flush()
    stats = pd.DataFrame(recs)
    stats.to_csv(cache_dir / "cache_stats.csv", index=False)
    return stats


def fit_normalizer(rows, size):
    """Mean/std of the per-slice-scaled pixels over exactly the rows given (training slices)."""
    n = len(rows) * size * size
    mean = rows["px_sum"].sum() / n
    var = rows["px_sumsq"].sum() / n - mean ** 2
    return dict(mean=float(mean), std=float(np.sqrt(var)),
                n_slices=int(len(rows)), n_patients=int(rows["patient_id"].nunique()))


# ----------------------------------------------------------------------------- augmentation
def _affine(img, mask, rot_deg, scale, flip, shift):
    """Identical geometric transform for image (bilinear) and mask (nearest)."""
    from scipy.ndimage import affine_transform
    h, w = img.shape
    c = np.array([(h - 1) / 2, (w - 1) / 2])
    th = np.deg2rad(rot_deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    F = np.diag([1.0, -1.0 if flip else 1.0])
    M = np.linalg.inv(scale * R @ F)
    t = np.asarray(shift) * np.array([h, w])
    offset = c - M @ (c + t)
    i2 = affine_transform(img, M, offset=offset, order=1, mode="constant", cval=0.0)
    m2 = affine_transform(mask.astype(np.float32), M, offset=offset, order=0, mode="constant", cval=0.0) > 0.5
    return i2.astype(np.float32), m2


def augment_pair(img01, mask, rng, cfg=AUG, intensity=True):
    """img01: float32 in [0,1]; mask: bool. Geometry hits both, intensity only the image."""
    flip = rng.random() < cfg["p_flip"]
    rot, sc, sh = 0.0, 1.0, (0.0, 0.0)
    if rng.random() < cfg["p_affine"]:
        rot = rng.uniform(-cfg["rot_deg"], cfg["rot_deg"])
        sc = rng.uniform(*cfg["scale"])
        sh = tuple(rng.uniform(-cfg["shift_frac"], cfg["shift_frac"], 2))
    if flip or rot != 0.0 or sc != 1.0 or sh != (0.0, 0.0):
        img01, mask = _affine(img01, mask, rot, sc, flip, sh)
    if intensity:
        if rng.random() < cfg["p_gamma"]:
            img01 = np.power(np.clip(img01, 0, 1), rng.uniform(*cfg["gamma"]))
        if rng.random() < cfg["p_contrast"]:
            m = img01.mean()
            img01 = (img01 - m) * rng.uniform(*cfg["contrast"]) + m
        if rng.random() < cfg["p_noise"]:
            img01 = img01 + rng.normal(0, rng.uniform(*cfg["noise_sigma"]), img01.shape)
        img01 = np.clip(img01, 0, 1)
    return img01.astype(np.float32), mask


class SliceDataset:
    """Framework-agnostic dataset (works with torch DataLoader). Augmentation is seeded
    per (seed, epoch, index), so the same call always gives the same sample."""

    def __init__(self, out_dir, rows, norm, augment=False, seed=42):
        cache = Path(out_dir) / "processed"
        self.images = np.load(cache / "images.npy", mmap_mode="r")
        self.masks = np.load(cache / "masks.npy", mmap_mode="r")
        self.rows = rows.reset_index(drop=True)
        self.norm, self.augment, self.seed, self.epoch = norm, augment, seed, 0

    def set_epoch(self, e):
        self.epoch = int(e)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows.iloc[i]
        ci = int(r["cache_index"])
        img = np.asarray(self.images[ci], np.float32)
        msk = np.asarray(self.masks[ci]) > 0
        if self.augment:
            rng = np.random.default_rng([self.seed, self.epoch, ci])
            img, msk = augment_pair(img, msk, rng)
        img = (img - self.norm["mean"]) / self.norm["std"]
        return dict(image=img[None].astype(np.float32), mask=msk[None].astype(np.float32),
                    label=CLASS_TO_ID[r["tumor_type"]], patient_id=str(r["patient_id"]), cache_index=ci)


def load_split(out_dir, split, fold=None):
    """Rows + normalization for 'train'/'val'/'test'. With fold=k: CV mode, rows are the
    non-test patients; split 'train' = folds != k, 'val' = fold k, normalization fit without fold k."""
    out_dir = Path(out_dir)
    m = pd.read_csv(out_dir / "splits" / "split_manifest.csv", dtype={"patient_id": str})
    norm = json.loads((out_dir / "processed" / "normalization.json").read_text())
    if fold is None:
        return m[m["split"] == split], {"mean": norm["mean"], "std": norm["std"]}
    pool = m[m["split"] != "test"]
    rows = pool[pool["cv_fold"] != fold] if split == "train" else pool[pool["cv_fold"] == fold]
    return rows, {"mean": norm["per_fold"][str(fold)]["mean"], "std": norm["per_fold"][str(fold)]["std"]}


# ----------------------------------------------------------------------------- verification
def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


def verify(full, pat, norm, out_dir, seed, test_frac, n_folds, cvind):
    checks = []

    def add(name, ok, detail):
        checks.append(dict(check=name, result="PASS" if ok else "FAIL", detail=detail))

    P = {s: set(full.loc[full.split == s, "patient_id"]) for s in ("train", "val", "test")}
    overlap = {f"{a}-{b}": len(P[a] & P[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    add("Patient overlap between splits", sum(overlap.values()) == 0, f"{overlap}")
    add("Every slice assigned to exactly one split",
        full["split"].isin(["train", "val", "test"]).all() and full["file_path"].is_unique,
        f"{len(full)} slices, {full['split'].isna().sum()} unassigned")
    add("One tumor type per patient", (pat["n_types"] == 1).all(), f"{len(pat)} patients")
    miss = [(s, c) for s in P for c in CLASSES
            if c not in set(full.loc[full.split == s, "tumor_type"])]
    add("All classes present in every split", not miss, "missing: none" if not miss else str(miss))
    pool = full[full.split != "test"]
    fold_ok = all(len(set(pool.loc[pool.cv_fold == a, "patient_id"]) & set(pool.loc[pool.cv_fold == b, "patient_id"])) == 0
                  for a in range(n_folds) for b in range(a + 1, n_folds))
    add("CV folds are patient-disjoint", fold_ok and (pool.cv_fold >= 0).all(), f"{n_folds} folds over {pool.patient_id.nunique()} patients")

    pat2 = make_splits(full[["file_path", "patient_id", "tumor_type", "slice_no", "cache_index"]], seed, test_frac, n_folds)[1]
    add("Split is reproducible (same seed, same result)", split_hash(pat2) == split_hash(pat), f"hash {split_hash(pat)[:12]}")

    tr = full[full.split == "train"]
    add("Normalization fitted on training slices only",
        norm["n_slices"] == len(tr) and norm["n_patients"] == tr.patient_id.nunique(),
        f"fit on {norm['n_slices']} slices / {norm['n_patients']} patients; train has {len(tr)} / {tr.patient_id.nunique()}")

    imgs = np.load(out_dir / "processed" / "images.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    pick = rng.choice(len(full), size=min(50, len(full)), replace=False)
    err = max(abs(float(np.asarray(imgs[i], np.float64).sum()) - float(full.loc[full.cache_index == i, "px_sum"].iloc[0])) for i in pick)
    add("Cache matches recorded statistics", err < 1e-3 * imgs.shape[1] * imgs.shape[2], f"max sum difference {err:.3g} on 50 slices")

    n_empty = int(full["mask_empty_after_resize"].sum())
    rel = ((full.mask_area_resized - full.mask_area_orig).abs() / full.mask_area_orig.clip(lower=1e-9))
    add("No mask lost by resizing", n_empty == 0,
        f"{n_empty} empty after resize; median area change {100 * rel.median():.1f}%, max {100 * rel.max():.1f}%")
    msk = np.load(out_dir / "processed" / "masks.npy", mmap_mode="r")
    add("Masks are binary after resizing", set(np.unique(msk[pick])) <= {0, 1}, "values in {0,1}")

    # augmentation: use the mask itself as the 'image'; after identical transforms the two must still coincide
    ds = [dice(a > 0.5, b) for a, b in
          (augment_pair(np.asarray(msk[i], np.float32), np.asarray(msk[i]) > 0, np.random.default_rng([1, int(i)]), intensity=False)
           for i in pick)]
    lost = sum(1 for i in pick
               if not augment_pair(np.asarray(msk[i], np.float32), np.asarray(msk[i]) > 0, np.random.default_rng([1, int(i)]), intensity=False)[1].any())
    add("Augmentation keeps image and mask aligned", float(np.mean(ds)) >= 0.9,
        f"mask-as-image test, mean Dice {np.mean(ds):.3f}, min {np.min(ds):.3f}, {lost}/{len(pick)} masks pushed out of frame")

    d = SliceDataset(out_dir, full[full.split == "train"].head(5), norm, augment=True, seed=seed)
    a, b = d[0], d[0]
    same = np.array_equal(a["image"], b["image"]) and np.array_equal(a["mask"], b["mask"])
    d.set_epoch(1)
    c = d[0]
    add("Augmentation is deterministic per (seed, epoch, slice)", same and not np.array_equal(a["image"], c["image"]),
        "same call repeats exactly; a new epoch gives a new augmentation")
    d_val = SliceDataset(out_dir, full[full.split == "val"].head(5), norm, augment=False)
    v1, v2 = d_val[0], d_val[0]
    add("No augmentation on val/test", np.array_equal(v1["image"], v2["image"]) and v1["image"].shape == (1, imgs.shape[1], imgs.shape[2]),
        f"output shape {v1['image'].shape}")

    # normalized distribution per split
    n_px = imgs.shape[1] * imgs.shape[2]
    rows = []
    for s in ("train", "val", "test"):
        g = full[full.split == s]
        m = g.px_sum.sum() / (len(g) * n_px)
        v = g.px_sumsq.sum() / (len(g) * n_px) - m ** 2
        rows.append(dict(split=s, slices=len(g), norm_mean=(m - norm["mean"]) / norm["std"], norm_std=np.sqrt(v) / norm["std"]))
    return checks, pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figures
def _outline(ax, mask):
    if mask.any():
        ax.contour(mask.astype(float), levels=[0.5], colors="red", linewidths=0.9)


def fig_before_after(full, out_dir, norm, path, seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    tr = full[full.split == "train"]
    picks = []
    for c in CLASSES:
        g = tr[(tr.tumor_type == c) & (tr.orig_h == tr.orig_h.max())]
        picks += list(g.iloc[rng.permutation(len(g))[:2]].itertuples())
    small = full[full.orig_h < full.orig_h.max()]
    if len(small):
        picks.append(next(small.iloc[rng.permutation(len(small))[:1]].itertuples()))
    imgs = np.load(out_dir / "processed" / "images.npy", mmap_mode="r")
    msks = np.load(out_dir / "processed" / "masks.npy", mmap_mode="r")
    fig, ax = plt.subplots(2, len(picks), figsize=(2.5 * len(picks), 5.6), squeeze=False)
    for j, r in enumerate(picks):
        raw, m0 = load_mat(r.file_path)
        ax[0, j].imshow(raw, cmap="gray"); _outline(ax[0, j], m0)
        ax[0, j].set_title(f"BEFORE  {r.tumor_type}\n{Path(str(r.file_path)).name}  {raw.shape[0]}px\nraw [{raw.min():.0f}, {raw.max():.0f}]", fontsize=7)
        x = (np.asarray(imgs[r.cache_index], np.float32) - norm["mean"]) / norm["std"]
        ax[1, j].imshow(x, cmap="gray"); _outline(ax[1, j], np.asarray(msks[r.cache_index]) > 0)
        ax[1, j].set_title(f"AFTER  {x.shape[0]}px\nz-score [{x.min():.2f}, {x.max():.2f}]\nmask {100 * np.asarray(msks[r.cache_index]).mean():.2f}%", fontsize=7)
    for a in ax.ravel():
        a.axis("off")
    fig.suptitle("Before / after preprocessing (red = tumor mask). After: robust scaling, resize, z-score with training statistics", fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.95], h_pad=3.0); fig.savefig(path, dpi=130); plt.close(fig)


def fig_augmentation(full, out_dir, norm, path, seed, n_aug=5):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tr = full[full.split == "train"]
    rng = np.random.default_rng(seed + 1)
    rows = pd.concat([tr[tr.tumor_type == c].iloc[rng.permutation((tr.tumor_type == c).sum())[:1]] for c in CLASSES] +
                     [tr.iloc[rng.permutation(len(tr))[:1]]])
    ds = SliceDataset(out_dir, rows, norm, augment=True, seed=seed)
    fig, ax = plt.subplots(len(rows), n_aug + 1, figsize=(2.3 * (n_aug + 1), 2.4 * len(rows)), squeeze=False)
    for i in range(len(rows)):
        ds.augment = False
        s = ds[i]
        ax[i, 0].imshow(s["image"][0], cmap="gray"); _outline(ax[i, 0], s["mask"][0] > 0)
        ax[i, 0].set_title(f"original ({rows.iloc[i].tumor_type})", fontsize=7)
        ds.augment = True
        for e in range(n_aug):
            ds.set_epoch(e)
            s = ds[i]
            ax[i, e + 1].imshow(s["image"][0], cmap="gray"); _outline(ax[i, e + 1], s["mask"][0] > 0)
            ax[i, e + 1].set_title(f"augmented (epoch {e})", fontsize=7)
    for a in ax.ravel():
        a.axis("off")
    fig.suptitle("Augmentation, training only: the red mask outline follows the image in every panel", fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(path, dpi=130); plt.close(fig)


# ----------------------------------------------------------------------------- report
def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def summary_table(full):
    rows = []
    for s in ("train", "val", "test", "ALL"):
        g = full if s == "ALL" else full[full.split == s]
        row = {"split": s, "patients": g.patient_id.nunique(), "slices": len(g)}
        for c in CLASSES:
            gc = g[g.tumor_type == c]
            row[f"{c} (pat/slices)"] = f"{gc.patient_id.nunique()} / {len(gc)}"
        row["share of slices"] = f"{100 * len(g) / len(full):.1f}%"
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="audit_out/manifest.csv")
    ap.add_argument("--out", default="week2_out", type=Path)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--p-low", type=float, default=1.0)
    ap.add_argument("--p-high", type=float, default=99.0)
    ap.add_argument("--cvind", default=None, help="path to the authors' cvind.mat (auto-detected if omitted)")
    ap.add_argument("--reuse-cache", action="store_true", help="skip rebuilding processed/images.npy if present")
    a = ap.parse_args()
    out = a.out
    for sub in ("splits", "processed", "figures"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    print("1/6 reading manifest and building patient-level splits")
    df = read_manifest(a.manifest)
    df, pat = make_splits(df, a.seed, a.test_frac, a.n_folds)
    print(f"    {len(df)} slices, {len(pat)} patients, split hash {split_hash(pat)[:12]}")

    print("2/6 building preprocessing cache")
    cache = out / "processed"
    if a.reuse_cache and (cache / "images.npy").exists() and (cache / "cache_stats.csv").exists():
        stats = pd.read_csv(cache / "cache_stats.csv")
        print("    reusing existing cache")
    else:
        stats = build_cache(df, cache, a.size, a.p_low, a.p_high)
    full = df.merge(stats, on="cache_index")
    size = int(np.load(cache / "images.npy", mmap_mode="r").shape[1])

    print("3/6 fitting normalization on training slices only")
    norm = fit_normalizer(full[full.split == "train"], size)
    norm["fit_on"] = "train split only (patient-disjoint from val and test)"
    norm["per_slice_step"] = f"clip to [p{a.p_low}, p{a.p_high}] of each slice, scale to [0,1]"
    norm["per_fold"] = {str(k): fit_normalizer(full[(full.split != "test") & (full.cv_fold != k)], size)
                        for k in range(a.n_folds)}
    (cache / "normalization.json").write_text(json.dumps(norm, indent=2))

    print("4/6 writing split manifests")
    cols = ["file_path", "patient_id", "tumor_type", "slice_no", "split", "cv_fold", "cache_index"]
    full[cols].to_csv(out / "splits" / "split_manifest.csv", index=False)
    for s in ("train", "val", "test"):
        full.loc[full.split == s, cols].to_csv(out / "splits" / f"{s}.csv", index=False)
    pat.drop(columns="n_types").to_csv(out / "splits" / "patients.csv", index=False)
    summ = summary_table(full)
    summ.to_csv(out / "splits" / "split_summary.csv", index=False)

    print("5/6 verifying")
    cvind = Path(a.cvind) if a.cvind else Path(str(full.file_path.iloc[0]).replace("\\", "/")).parent.parent / "cvind.mat"
    authors = check_authors_folds(full, cvind) if cvind.exists() else dict(available=False, reason=f"{cvind} not found")
    checks, norm_split = verify(full, pat, norm, out, a.seed, a.test_frac, a.n_folds, cvind)

    print("6/6 drawing grids")
    fig_before_after(full, out, norm, out / "figures" / "preprocessing_before_after.png", a.seed)
    fig_augmentation(full, out, norm, out / "figures" / "augmentation_examples.png", a.seed)

    cfg = dict(seed=a.seed, size=size, test_frac=a.test_frac, n_folds=a.n_folds, p_low=a.p_low, p_high=a.p_high,
               augmentation=AUG, split_hash=split_hash(pat), python=platform.python_version(),
               numpy=np.__version__, pandas=pd.__version__)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    ck = pd.DataFrame(checks)
    lines = ["# Week 02 verification report", "",
             f"Seed {a.seed} | image size {size}x{size} | split hash `{split_hash(pat)[:12]}`", "",
             "## Splits (patient-disjoint, stratified by tumor type)", "", md_table(summ), "",
             f"Test = {a.test_frac:.0%} of patients per class. The remaining patients are in {a.n_folds} CV folds; "
             "default val = fold 0, train = folds 1-4.", "",
             "## Checks", "", md_table(ck), "",
             "## Normalization", "",
             f"Fitted on {norm['n_slices']} training slices ({norm['n_patients']} patients): mean {norm['mean']:.4f}, std {norm['std']:.4f} "
             "(on per-slice [0,1] intensities). Applied unchanged to val and test.", "",
             md_table(norm_split.round(3)), "",
             "Train should be close to mean 0, std 1; val and test close to it but not identical.", "",
             "## Authors' own folds (cvind.mat)", "", json.dumps(authors, indent=2), ""]
    (out / "verification_report.md").write_text("\n".join(lines))

    print("\n" + summ.to_string(index=False))
    print("\n" + ck[["check", "result", "detail"]].to_string(index=False))
    print("\nAuthors' folds:", authors)
    print("\nOutputs in", out.resolve())
    if (ck["result"] == "FAIL").any():
        sys.exit("One or more checks FAILED - see verification_report.md")


if __name__ == "__main__":
    main()
