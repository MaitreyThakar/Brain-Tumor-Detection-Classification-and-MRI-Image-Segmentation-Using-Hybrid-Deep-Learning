#!/usr/bin/env python3
"""
Week 01 - MRI brain tumor dataset audit.

Builds a manifest (file path, patient ID, tumor type, slice count, mask path
+ QC columns), checks image/mask alignment, records exclusions and writes a
dataset audit with usable counts per tumor category.

Supported layouts (auto-detected per file, so mixed roots work):
  1. 2D slices  : .png .jpg .jpeg .tif .tiff   (class folder + optional masks)
  2. Cheng/Figshare brain tumor set : .mat  (cjdata: image, tumorMask, label, PID)
  3. 3D volumes : .nii / .nii.gz  (BraTS-style *_seg.nii.gz masks)

Usage:
  python audit_dataset.py --root /path/to/data --out audit_out
  python audit_dataset.py --root data --out out --patient-regex "(?P<pid>P\\d+)"
"""
import argparse, hashlib, json, re, sys
from pathlib import Path

import numpy as np
import pandas as pd

IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
MASK_DIRS = {"mask", "masks", "label", "labels", "seg", "segmentation", "gt", "groundtruth"}
IMG_DIRS = {"image", "images", "img", "imgs", "scans"}
SPLIT_DIRS = {"train", "training", "test", "testing", "val", "valid", "validation"}
MASK_SUFFIXES = ["_mask", "-mask", "_seg", "-seg", "_label", "_gt", "_segmentation", "mask_", ""]
CHENG_LABELS = {1: "meningioma", 2: "glioma", 3: "pituitary"}
NIFTI_MOD_TOKENS = ("_t1ce", "_t1gd", "_t1", "_t2", "_flair", "_seg")
NO_TUMOR_NAMES = {"notumor", "no_tumor", "no tumor", "normal", "healthy", "control"}


# --------------------------------------------------------------------------- helpers
def sha1(path, chunk=1 << 20):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def norm_class(name):
    n = name.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {"no_tumor": "notumor", "normal": "notumor", "healthy": "notumor",
               "meningioma_tumor": "meningioma", "glioma_tumor": "glioma",
               "pituitary_tumor": "pituitary", "hgg": "glioma", "lgg": "glioma"}
    return aliases.get(n, n)


def class_from_path(path, root):
    rel = path.relative_to(root).parts[:-1]
    for part in reversed(rel):
        if part.lower() not in MASK_DIRS | IMG_DIRS | SPLIT_DIRS:
            return norm_class(part)
    return "unknown"


def split_from_path(path, root):
    for part in path.relative_to(root).parts[:-1]:
        if part.lower() in SPLIT_DIRS:
            return part.lower()
    return ""


def patient_from_name(stem, regex):
    if regex:
        m = re.search(regex, stem)
        if m:
            return (m.groupdict().get("pid") or m.group(1) if m.groups() else m.group(0)), "filename_regex"
    # common conventions: P001_slice12, patient_12-..., Tr-gl_0123, BraTS2021_00012
    for pat in (r"(?i)(patient[_-]?\d+)", r"(?i)(P[_-]?\d{2,})", r"(?i)(BraTS\d*_\d+)",
                r"(?i)((?:Tr|Te)-[a-z]{2}_\d+)"):
        m = re.search(pat, stem)
        if m:
            return m.group(1), "filename_regex"
    return "", "unknown"


def find_mask_2d(img_path, root):
    stem = img_path.stem
    parent = img_path.parent
    cands = []
    # same folder, suffix variants
    for suf in MASK_SUFFIXES:
        if suf.endswith("_"):
            cands += [parent / f"{suf}{stem}{e}" for e in IMG_EXT]
        elif suf:
            cands += [parent / f"{stem}{suf}{e}" for e in IMG_EXT]
    # sibling mask dir (images/ -> masks/) and mask dir with class folder
    bases = [parent.parent / m for m in MASK_DIRS] + [parent / m for m in MASK_DIRS]
    if parent.name.lower() in IMG_DIRS:
        bases += [parent.parent.parent / m / parent.parent.name for m in MASK_DIRS]
    for base in bases:
        for suf in MASK_SUFFIXES:
            if suf.endswith("_"):
                cands += [base / f"{suf}{stem}{e}" for e in IMG_EXT]
            else:
                cands += [base / f"{stem}{suf}{e}" for e in IMG_EXT]
    for c in cands:
        if c.exists() and c != img_path:
            return c
    return None


def mask_stats(arr):
    a = np.asarray(arr)
    uniq = np.unique(a)
    binary = set(np.unique((a > 0).astype(np.uint8))) <= {0, 1} and (
        len(uniq) <= 2 or len(uniq) <= 4)  # tolerate 0/255, 0/1, JPEG-free
    nz = float((a > 0).mean()) * 100
    return {"mask_unique_values": int(len(uniq)), "mask_nonempty": bool((a > 0).any()),
            "mask_area_pct": round(nz, 4), "mask_binary_like": bool(len(uniq) <= 2)}


# --------------------------------------------------------------------------- readers
def read_2d(img_path, root, regex):
    from PIL import Image
    row = {"file_path": str(img_path), "format": img_path.suffix.lower().lstrip("."),
           "dataset": split_from_path(img_path, root) or "", "slice_count": 1,
           "mask_path": "", "tumor_type": class_from_path(img_path, root)}
    row["patient_id"], row["patient_id_source"] = patient_from_name(img_path.stem, regex)
    try:
        with Image.open(img_path) as im:
            im.load()
            row["height"], row["width"] = im.size[1], im.size[0]
            row["channels"] = len(im.getbands())
            arr = np.asarray(im.convert("L"))
        row["image_blank"] = bool(arr.max() == arr.min())
        row["sha1"] = sha1(img_path)
    except Exception as e:  # unreadable / corrupt
        row["status"], row["exclusion_reason"] = "excluded", f"unreadable_image: {type(e).__name__}"
        return [row]

    m = find_mask_2d(img_path, root)
    if m is None:
        row["mask_found"] = False
    else:
        row["mask_found"], row["mask_path"] = True, str(m)
        try:
            with Image.open(m) as mi:
                mi.load()
                row["mask_height"], row["mask_width"] = mi.size[1], mi.size[0]
                marr = np.asarray(mi.convert("L"))
            row.update(mask_stats(marr))
            row["mask_shape_match"] = (mi.size == im.size)
        except Exception as e:
            row["mask_found"] = False
            row["exclusion_reason"] = f"unreadable_mask: {type(e).__name__}"
    return [row]


def read_mat(path, root, regex):
    """Cheng/Figshare .mat (v7.3 HDF5 or older). Image and mask live in the same file."""
    row = {"file_path": str(path), "format": "mat", "dataset": split_from_path(path, root),
           "mask_path": str(path), "patient_id_source": "unknown"}
    try:
        try:
            import h5py
            with h5py.File(path, "r") as f:
                d = f["cjdata"]
                img = np.array(d["image"]).T
                msk = np.array(d["tumorMask"]).T
                label = int(np.array(d["label"]).ravel()[0])
                pid = "".join(chr(int(c)) for c in np.array(d["PID"]).ravel())
        except (OSError, ImportError):
            from scipy.io import loadmat
            d = loadmat(path, struct_as_record=False, squeeze_me=True)["cjdata"]
            img, msk, label, pid = d.image, d.tumorMask, int(d.label), str(d.PID)
    except KeyError:
        return []  # .mat without a 'cjdata' scan record (e.g. cvind.mat fold index): not a scan, skip
    except Exception as e:
        row.update(status="excluded", exclusion_reason=f"unreadable_mat: {type(e).__name__}",
                   patient_id="", tumor_type="unknown", slice_count=1)
        return [row]
    row.update(patient_id=pid.strip(), patient_id_source="file_metadata" if pid.strip() else "unknown",
               tumor_type=CHENG_LABELS.get(label, f"label_{label}"), slice_count=1,
               height=img.shape[0], width=img.shape[1], channels=1,
               mask_height=msk.shape[0], mask_width=msk.shape[1], mask_found=True,
               mask_shape_match=img.shape == msk.shape, image_blank=bool(img.max() == img.min()),
               sha1=sha1(path))
    row.update(mask_stats(msk))
    return [row]


def read_nifti(path, root, regex):
    """One row per volume. Images = non-seg NIfTI files; mask = matching *_seg file."""
    import nibabel as nib
    name = path.name
    base = re.sub(r"\.nii(\.gz)?$", "", name)
    row = {"file_path": str(path), "format": "nifti", "dataset": split_from_path(path, root),
           "tumor_type": class_from_path(path, root), "mask_path": ""}
    # patient id: BraTS puts it in the folder name; fall back to filename
    pid, src = patient_from_name(path.parent.name, regex)
    if not pid:
        pid, src = patient_from_name(base, regex)
    if not pid and path.parent != root:
        pid, src = path.parent.name, "folder_name"
    row["patient_id"], row["patient_id_source"] = pid, src
    if row["tumor_type"] == "unknown" or row["tumor_type"] == norm_class(path.parent.name):
        row["tumor_type"] = "glioma" if "brats" in str(path).lower() else row["tumor_type"]

    # mask discovery: replace modality token with _seg, else any *seg* in same folder
    seg = None
    stem_nomod = re.sub("|".join(NIFTI_MOD_TOKENS) + r"$", "", base, flags=re.I)
    for cand in list(path.parent.glob(f"{stem_nomod}_seg.nii*")) + \
            [c for c in path.parent.glob("*.nii*") if re.search(r"seg|mask|label", c.name, re.I) and c != path]:
        seg = cand
        break
    try:
        img = nib.load(str(path))
        row.update(height=img.shape[0], width=img.shape[1], slice_count=img.shape[2] if img.ndim >= 3 else 1,
                   channels=img.shape[3] if img.ndim == 4 else 1, sha1=sha1(path))
    except Exception as e:
        row.update(status="excluded", exclusion_reason=f"unreadable_volume: {type(e).__name__}",
                   slice_count=0)
        return [row]
    if seg is None:
        row["mask_found"] = False
        return [row]
    try:
        m = nib.load(str(seg))
        marr = np.asarray(m.dataobj)
        row.update(mask_path=str(seg), mask_found=True, mask_height=m.shape[0], mask_width=m.shape[1],
                   mask_shape_match=tuple(m.shape[:3]) == tuple(img.shape[:3]),
                   affine_match=bool(np.allclose(m.affine, img.affine, atol=1e-3)))
        row.update(mask_stats(marr))
        row["mask_slices_with_tumor"] = int((marr.reshape(marr.shape[0], marr.shape[1], -1) > 0).any(axis=(0, 1)).sum())
    except Exception as e:
        row.update(mask_found=False, exclusion_reason=f"unreadable_mask: {type(e).__name__}")
    return [row]


# --------------------------------------------------------------------------- audit
def build_manifest(root, regex):
    rows = []
    files = sorted(p for p in root.rglob("*") if p.is_file() and not p.name.startswith("."))
    for p in files:
        ext = "".join(p.suffixes[-2:]).lower() if p.name.lower().endswith(".nii.gz") else p.suffix.lower()
        parts_l = {x.lower() for x in p.relative_to(root).parts[:-1]}
        if ext in IMG_EXT:
            if parts_l & MASK_DIRS or re.search(r"(_mask|-mask|_seg|_label|_gt)$", p.stem, re.I):
                continue  # masks are attached to their image, not listed as images
            rows += read_2d(p, root, regex)
        elif ext == ".mat":
            rows += read_mat(p, root, regex)
        elif ext in (".nii", ".nii.gz"):
            if re.search(r"seg|mask|label", p.name, re.I):
                continue
            # BraTS has 4 modalities per patient: keep one row per patient, prefer t1ce/t1gd then t1
            sibs = [s for s in p.parent.glob("*.nii*") if not re.search(r"seg|mask|label", s.name, re.I)]
            if len(sibs) > 1:
                pref = sorted(sibs, key=lambda s: (0 if re.search(r"t1ce|t1gd", s.name, re.I) else
                                                   1 if re.search(r"_t1\.", s.name, re.I) else 2, s.name))[0]
                if p != pref:
                    continue
            rows += read_nifti(p, root, regex)
    return pd.DataFrame(rows)


def apply_checks(df):
    df = df.copy()
    for c, d in [("status", ""), ("exclusion_reason", ""), ("warnings", "")]:
        if c not in df: df[c] = d
    df["status"] = df["status"].fillna("").replace("", "usable")
    df["exclusion_reason"] = df["exclusion_reason"].fillna("")
    df["warnings"] = df["warnings"].fillna("")
    for c in ["mask_found", "mask_shape_match", "mask_nonempty", "image_blank", "affine_match", "mask_binary_like"]:
        if c not in df: df[c] = np.nan
    def excl(i, reason):
        if df.at[i, "status"] != "excluded":
            df.at[i, "status"], df.at[i, "exclusion_reason"] = "excluded", reason
    def warn(i, w):
        df.at[i, "warnings"] = (df.at[i, "warnings"] + "; " if df.at[i, "warnings"] else "") + w

    dup_first = df.duplicated("sha1", keep="first") & df["sha1"].notna() if "sha1" in df else pd.Series(False, index=df.index)
    for i, r in df.iterrows():
        if r["status"] == "excluded":
            continue
        tt = r["tumor_type"]
        is_normal = tt in NO_TUMOR_NAMES or tt == "notumor"
        if dup_first.get(i, False):
            excl(i, "duplicate_image_content"); continue
        if r["image_blank"] is True:
            excl(i, "blank_image"); continue
        if tt in ("unknown", ""):
            excl(i, "tumor_type_unresolved"); continue
        if is_normal:
            if r["mask_found"] is True and r["mask_nonempty"] is True:
                warn(i, "normal_scan_has_nonempty_mask")
            continue  # normals do not need masks
        if r["mask_found"] is not True:
            df.at[i, "status"] = "classification_only"
            df.at[i, "exclusion_reason"] = "no_mask (usable for classification, not segmentation)"
            continue
        if r["mask_shape_match"] is False:
            excl(i, "image_mask_shape_mismatch"); continue
        if r["affine_match"] is False:
            excl(i, "image_mask_affine_mismatch"); continue
        if r["mask_nonempty"] is False:
            excl(i, "empty_mask_for_tumor_class"); continue
        if r["mask_binary_like"] is False:
            warn(i, "multi_label_mask")
        if r["patient_id_source"] == "unknown":
            warn(i, "no_patient_id")

    # patient-level integrity (works on all non-excluded rows with an ID)
    has = df[(df["patient_id"].astype(str) != "") & (df["status"] != "excluded")]
    conflict = has.groupby("patient_id")["tumor_type"].nunique()
    for pid in conflict[conflict > 1].index:
        for i in df.index[df["patient_id"] == pid]:
            warn(i, "patient_has_multiple_tumor_types")
    if "dataset" in df and df["dataset"].astype(str).str.len().gt(0).any():
        sp = has.groupby("patient_id")["dataset"].nunique()
        for pid in sp[sp > 1].index:
            for i in df.index[df["patient_id"] == pid]:
                warn(i, "patient_leaks_across_splits")
    return df


def collapse_patients(df):
    """patient_id + tumor_type -> slice rows; slice_count in the manifest is per file,
    patient-level counts are in the audit."""
    return df


def write_outputs(df, out):
    out.mkdir(parents=True, exist_ok=True)
    cols = ["file_path", "patient_id", "tumor_type", "slice_count", "mask_path"]
    extra = [c for c in df.columns if c not in cols]
    df[cols + extra].to_csv(out / "manifest.csv", index=False)
    df[df["status"] == "excluded"][cols + ["exclusion_reason"]].to_csv(out / "exclusions.csv", index=False)

    usable_seg = df[df["status"] == "usable"]
    usable_cls = df[df["status"].isin(["usable", "classification_only"])]
    cats = sorted(df["tumor_type"].unique())

    def pcount(sub):
        s = sub[sub["patient_id"].astype(str) != ""]
        return s.groupby("tumor_type")["patient_id"].nunique()

    summary = pd.DataFrame({
        "files_found": df.groupby("tumor_type").size(),
        "excluded": df[df.status == "excluded"].groupby("tumor_type").size(),
        "classification_only": df[df.status == "classification_only"].groupby("tumor_type").size(),
        "usable_for_classification": usable_cls.groupby("tumor_type").size(),
        "usable_for_segmentation": usable_seg.groupby("tumor_type").size(),
        "slices_usable_seg": usable_seg.groupby("tumor_type")["slice_count"].sum(),
        "patients_with_id": pcount(df),
        "patients_usable_seg": pcount(usable_seg),
    }).reindex(cats).fillna(0).astype(int)
    summary.loc["TOTAL"] = summary.sum()
    summary.to_csv(out / "usable_counts_per_category.csv")

    n = len(df)
    n_id = int((df["patient_id"].astype(str) != "").sum())
    reasons = df[df.status == "excluded"]["exclusion_reason"].str.split(":").str[0].value_counts()
    warn_counts = df["warnings"].str.split("; ").explode().replace("", np.nan).dropna().value_counts()
    cov = {
        "files_total": n,
        "patient_id_coverage_pct": round(100 * n_id / n, 2) if n else 0,
        "mask_coverage_pct_of_tumor_files": round(
            100 * (df[~df.tumor_type.isin(NO_TUMOR_NAMES)]["mask_found"] == True).mean(), 2) if n else 0,
        "patient_level_split_possible": bool(n and n_id / n > 0.99),
    }
    (out / "audit_summary.json").write_text(json.dumps(
        {"coverage": cov, "exclusion_reasons": reasons.to_dict(), "warnings": warn_counts.to_dict(),
         "usable_counts": summary.to_dict(orient="index")}, indent=2))

    md = ["# Dataset Audit - Brain Tumor MRI (Week 01)", "",
          f"- Files inventoried: **{n}**",
          f"- Patient-ID coverage: **{cov['patient_id_coverage_pct']}%** "
          f"({'patient-level splits feasible' if cov['patient_level_split_possible'] else 'PATIENT-LEVEL SPLIT NOT SAFE - IDs missing/derived'})",
          f"- Mask coverage (tumor classes): **{cov['mask_coverage_pct_of_tumor_files']}%**", "",
          "## Usable counts per category", "", summary.to_markdown(), "",
          "## Exclusions by reason", "",
          (reasons.to_markdown() if len(reasons) else "None"), "",
          "## Warnings (kept, but review)", "",
          (warn_counts.to_markdown() if len(warn_counts) else "None"), "",
          "## Definitions", "",
          "- **usable_for_segmentation**: image readable, mask present, same shape (and affine for NIfTI), mask non-empty, not a duplicate.",
          "- **classification_only**: valid image with a tumor label but no mask.",
          "- **excluded**: see `exclusions.csv` for file-level reasons.",
          "- Patient IDs from `file_metadata` are trusted; `filename_regex`/`folder_name` IDs should be spot-checked; "
          "`unknown` means no patient-level split is possible for that file.", "",
          "_Research use only. Not a clinical diagnostic dataset audit._"]
    (out / "audit_report.md").write_text("\n".join(md))
    return summary, cov, reasons, warn_counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", default="audit_out", type=Path)
    ap.add_argument("--patient-regex", default=None,
                    help="regex with group 'pid' applied to filename stem (2D images)")
    a = ap.parse_args()
    if not a.root.exists():
        sys.exit(f"root not found: {a.root}")
    df = build_manifest(a.root, a.patient_regex)
    if df.empty:
        sys.exit("No supported scan files found under root.")
    df = apply_checks(df)
    summary, cov, reasons, warns = write_outputs(df, a.out)
    print(summary.to_string()); print(); print(json.dumps(cov, indent=2))
    print("\nExclusions:\n", reasons.to_string() if len(reasons) else "none")
    print("\nOutputs written to", a.out.resolve())


if __name__ == "__main__":
    main()