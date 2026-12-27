#!/usr/bin/env python3
"""
Visual image-mask alignment check for the Cheng .mat dataset.
Reads audit_out/manifest.csv, samples N random slices per tumor class and saves
one grid PNG per class with the tumor mask outline in red over the scan.

Usage:
  python overlay_check.py --manifest audit_out/manifest.csv --out overlays --n 16
  python overlay_check.py --manifest audit_out/manifest.csv --out overlays --small-only   # the 256x256 slices
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion


def load_mat(path):
    try:
        import h5py
        with h5py.File(path, "r") as f:
            d = f["cjdata"]
            return np.array(d["image"]).T.astype(float), np.array(d["tumorMask"]).T > 0
    except OSError:
        from scipy.io import loadmat
        d = loadmat(path, struct_as_record=False, squeeze_me=True)["cjdata"]
        return np.asarray(d.image, float), np.asarray(d.tumorMask) > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="audit_out/manifest.csv")
    ap.add_argument("--out", default="overlays")
    ap.add_argument("--n", type=int, default=16, help="slices per class")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--small-only", action="store_true", help="only slices smaller than 512x512")
    a = ap.parse_args()

    m = pd.read_csv(a.manifest)
    m = m[m["file_path"].str.endswith(".mat")]
    if a.small_only:
        m = m[m["height"] < 512]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    for cls, g in m.groupby("tumor_type"):
        g = g.iloc[rng.permutation(len(g))[: a.n]]
        cols = 4
        rows = int(np.ceil(len(g) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.4), squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for ax, (_, r) in zip(axes.ravel(), g.iterrows()):
            img, mask = load_mat(r["file_path"])
            lo, hi = np.percentile(img, [1, 99])
            img = np.clip((img - lo) / (hi - lo + 1e-9), 0, 1)
            edge = mask & ~binary_erosion(mask, iterations=1)
            rgb = np.stack([img] * 3, -1)
            rgb[edge] = [1, 0, 0]
            ax.imshow(rgb)
            ax.set_title(f"{Path(r['file_path']).name} | pt {r['patient_id']}\n"
                         f"{img.shape[0]}px | mask {mask.mean()*100:.2f}%", fontsize=7)
        fig.suptitle(f"{cls}: red outline = tumor mask", fontsize=11)
        fig.tight_layout()
        fp = out / f"overlay_{cls}{'_small' if a.small_only else ''}.png"
        fig.savefig(fp, dpi=110); plt.close(fig)
        print("saved", fp)


if __name__ == "__main__":
    main()