"""
Filter the RealWaste dataset to the six project classes and split it 70/15/15
with image readability validation, exact MD5 deduplication, and perceptual-hash
near-duplicate clustering so related images never cross train/val/test splits.

Usage (from the repository root):
    python src/prepare_realwaste.py "C:\\path\\to\\extracted\\realwaste"

Output:
    Data/RealWaste/{train,val,test}/<class>/
    Data/RealWaste/manifest.csv
    Data/RealWaste/prep_report.json
"""

import argparse
import csv
import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
DEPLOYMENT_DIR = REPO_ROOT / "Deployment"
for p in (str(SRC_DIR), str(DEPLOYMENT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
from PIL import Image, ImageOps

from common import (
    DHASH_MAX_DIST,
    IMAGE_SUFFIXES,
    REALWASTE_DIR,
    SEED,
    THUMB_MAX_MAE,
    TRASHNET_TEST,
    TRASHNET_TRAIN,
    load_labels,
)

# RealWaste folder name (lower case) -> project label
CLASS_MAP = {
    "cardboard": "cardboard",
    "glass": "glass",
    "metal": "metal",
    "paper": "paper",
    "plastic": "plastic",
    "miscellaneous trash": "trash",
}
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15


def compute_fingerprint(path, max_dhash_dist=DHASH_MAX_DIST):
    """
    Validate readability and compute (md5, dhash64, rgb_thumb_16x16, is_flat).
    Raises Exception if the image cannot be opened or decoded.
    """
    import hashlib

    p = Path(path)
    raw = p.read_bytes()
    digest = hashlib.md5(raw).hexdigest()

    with Image.open(p) as verify_img:
        verify_img.verify()

    with Image.open(p) as img:
        img.load()
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        gray = rgb.convert("L")
        resample = getattr(Image, "Resampling", Image).LANCZOS
        d_arr = np.asarray(gray.resize((9, 8), resample=resample), dtype=np.int16)
        bits = (d_arr[:, 1:] > d_arr[:, :-1]).flatten()
        dhash = 0
        for b in bits:
            dhash = (dhash << 1) | int(b)
        thumb = np.asarray(rgb.resize((16, 16), resample=resample), dtype=np.float32).flatten()
        is_flat = float(np.std(d_arr)) < 1.0
    return digest, dhash, thumb, is_flat


def fingerprints_match(fp_a, fp_b, max_dhash_dist=DHASH_MAX_DIST, max_mae=THUMB_MAX_MAE):
    """Compare (dhash, thumb, is_flat) tuples for near-duplicate similarity."""
    dhash_a, thumb_a, flat_a = fp_a
    dhash_b, thumb_b, flat_b = fp_b
    if (dhash_a ^ dhash_b).bit_count() > max_dhash_dist:
        return False
    mae = float(np.mean(np.abs(thumb_a - thumb_b)))
    if flat_a and flat_b:
        return mae <= 1.0
    return mae <= max_mae


def find_class_dirs(source):
    found = {}
    ignored_dirs = []
    for d in sorted(p for p in [source, *source.rglob("*")] if p.is_dir()):
        raw_name = d.name.strip().lower()
        label = CLASS_MAP.get(raw_name)
        if label is None:
            if d != source and any(c.suffix.lower() in IMAGE_SUFFIXES for c in d.iterdir() if c.is_file()):
                ignored_dirs.append(d.name)
            continue
        if label in found:
            raise SystemExit(
                f"Two folders match '{label}':\n  {found[label]}\n  {d}\n"
                "Point the script at the RealWaste folder only."
            )
        found[label] = d
    missing = sorted(set(CLASS_MAP.values()) - set(found))
    if missing:
        raise SystemExit(f"Could not find RealWaste folders for: {', '.join(missing)} under {source}")
    return found, sorted(set(ignored_dirs))


class _UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _assign_clusters_to_splits(clusters, seed):
    """
    Assign list of clusters (each cluster is a list of item dicts) into
    val (~15%), test (~15%), train (~70%) without splitting any cluster.
    """
    rng = random.Random(seed)
    ordered = list(clusters)
    rng.shuffle(ordered)

    total = sum(len(c) for c in ordered)
    n_val_target = round(total * VAL_FRACTION)
    n_test_target = round(total * TEST_FRACTION)

    if len(ordered) >= 3:
        n_val_target = max(1, n_val_target)
        n_test_target = max(1, n_test_target)

    val_items, test_items, train_items = [], [], []
    val_clusters, test_clusters, train_clusters = [], [], []

    idx = 0
    while idx < len(ordered):
        remaining_clusters = len(ordered) - idx
        if len(ordered) >= 3 and remaining_clusters <= 2:
            break
        if len(val_items) >= n_val_target and (len(ordered) < 3 or len(val_clusters) >= 1):
            break
        val_clusters.append(ordered[idx])
        val_items.extend(ordered[idx])
        idx += 1

    while idx < len(ordered):
        remaining_clusters = len(ordered) - idx
        if len(ordered) >= 3 and remaining_clusters <= 1:
            break
        if len(test_items) >= n_test_target and (len(ordered) < 3 or len(test_clusters) >= 1):
            break
        test_clusters.append(ordered[idx])
        test_items.extend(ordered[idx])
        idx += 1

    while idx < len(ordered):
        train_clusters.append(ordered[idx])
        train_items.extend(ordered[idx])
        idx += 1

    return {"val": val_items, "test": test_items, "train": train_items}


def prepare(
    source,
    out=REALWASTE_DIR,
    seed=SEED,
    overwrite=False,
    existing_dirs=(TRASHNET_TRAIN, TRASHNET_TEST),
):
    source, out = Path(source).resolve(), Path(out).resolve()
    if not source.is_dir():
        raise SystemExit(f"Source folder not found: {source}")
    if source == out or out in source.parents or source in out.parents:
        raise SystemExit("Source and output folders must be separate.")
    class_dirs, ignored_dirs = find_class_dirs(source)

    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise SystemExit(f"{out} already exists. Use --overwrite to rebuild it.")
        if not (out / "manifest.csv").exists():
            raise SystemExit(f"{out} was not created by this script, so it will not be deleted.")
        shutil.rmtree(out)

    # 1. Fingerprint existing TrashNet images to block exact and near duplicates.
    existing_md5s = {}
    existing_fps = []
    for folder in existing_dirs:
        if Path(folder).is_dir():
            for p in sorted(Path(folder).rglob("*")):
                if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES:
                    digest, dhash, thumb, is_flat = compute_fingerprint(p)
                    existing_md5s.setdefault(digest, str(p))
                    existing_fps.append((str(p), (dhash, thumb, is_flat)))

    labels = load_labels()
    seen_md5s = dict(existing_md5s)
    candidates = []
    ignored_counts = {}
    for dname in ignored_dirs:
        dpath = source / dname if (source / dname).is_dir() else next((p for p in source.rglob(dname) if p.is_dir()), None)
        if dpath is not None:
            ignored_counts[dname] = sum(1 for c in dpath.iterdir() if c.is_file() and c.suffix.lower() in IMAGE_SUFFIXES)

    stats = {
        "source_dir": str(source),
        "ignored_source_classes": ignored_dirs,
        "ignored_source_counts": ignored_counts,
        "skipped_corrupt": 0,
        "skipped_existing_exact": 0,
        "skipped_existing_near": 0,
        "skipped_realwaste_exact": 0,
        "skipped_cross_class_near": 0,
        "corrupt_files": [],
        "excluded_files": [],
        "cross_class_conflicts": [],
        "near_duplicate_groups": [],
    }

    # 2. Validate readability and deduplicate exact + TrashNet near-duplicates.
    for label in labels:
        for p in sorted(class_dirs[label].iterdir()):
            if not p.is_file() or p.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            try:
                digest, dhash, thumb, is_flat = compute_fingerprint(p)
            except Exception as exc:
                stats["skipped_corrupt"] += 1
                stats["corrupt_files"].append({"file": str(p), "error": str(exc)})
                stats["excluded_files"].append({
                    "file": p.name,
                    "source_class": class_dirs[label].name,
                    "reason": "corrupt_unreadable",
                    "detail": str(exc),
                })
                continue

            if digest in existing_md5s:
                stats["skipped_existing_exact"] += 1
                stats["excluded_files"].append({
                    "file": p.name,
                    "source_class": class_dirs[label].name,
                    "reason": "exact_duplicate_of_trashnet",
                    "matched_reference": existing_md5s[digest],
                    "md5": digest,
                })
                continue
            if digest in seen_md5s:
                stats["skipped_realwaste_exact"] += 1
                stats["excluded_files"].append({
                    "file": p.name,
                    "source_class": class_dirs[label].name,
                    "reason": "exact_duplicate_within_realwaste",
                    "matched_reference": seen_md5s[digest],
                    "md5": digest,
                })
                continue

            fp = (dhash, thumb, is_flat)
            near_ref = next((ref_path for ref_path, ref_fp in existing_fps if fingerprints_match(fp, ref_fp)), None)
            if near_ref is not None:
                stats["skipped_existing_near"] += 1
                stats["excluded_files"].append({
                    "file": p.name,
                    "source_class": class_dirs[label].name,
                    "reason": "near_duplicate_of_trashnet",
                    "matched_reference": near_ref,
                    "md5": digest,
                })
                continue

            seen_md5s[digest] = str(p)
            candidates.append({
                "path": p,
                "label": label,
                "source_class": class_dirs[label].name,
                "md5": digest,
                "dhash": f"{dhash:016x}",
                "fp": fp,
            })

    # 3. Cluster near-duplicates within RealWaste across all classes.
    uf = _UnionFind(len(candidates))
    for i in range(len(candidates)):
        fp_i = candidates[i]["fp"]
        for j in range(i + 1, len(candidates)):
            if fingerprints_match(fp_i, candidates[j]["fp"]):
                uf.union(i, j)

    grouped = defaultdict(list)
    for idx, item in enumerate(candidates):
        grouped[uf.find(idx)].append(item)

    clusters_by_class = defaultdict(list)
    cluster_counter = 0
    for _, items in sorted(grouped.items()):
        distinct_labels = {it["label"] for it in items}
        if len(distinct_labels) > 1:
            stats["skipped_cross_class_near"] += len(items)
            conflict_group = [
                {"label": it["label"], "source_class": it["source_class"], "file": it["path"].name, "md5": it["md5"]}
                for it in items
            ]
            stats["cross_class_conflicts"].append(conflict_group)
            for it in items:
                stats["excluded_files"].append({
                    "file": it["path"].name,
                    "source_class": it["source_class"],
                    "reason": "cross_class_near_duplicate",
                    "matched_reference": ", ".join(f"{o['source_class']}/{o['file']}" for o in conflict_group if o["file"] != it["path"].name),
                    "md5": it["md5"],
                })
            continue
        cluster_id = f"rw_c{cluster_counter:05d}"
        cluster_counter += 1
        for it in items:
            it["cluster_id"] = cluster_id
        clusters_by_class[items[0]["label"]].append(items)

    # 4. Split entire near-duplicate clusters into train / val / test per class.
    manifest = []
    out.mkdir(parents=True, exist_ok=True)
    for class_idx, label in enumerate(labels):
        parts = _assign_clusters_to_splits(clusters_by_class[label], seed + class_idx)
        for split, items in parts.items():
            target = out / split / label
            target.mkdir(parents=True, exist_ok=True)
            for item in items:
                shutil.copy2(item["path"], target / item["path"].name)
                manifest.append({
                    "split": split,
                    "label": label,
                    "file": item["path"].name,
                    "md5": item["md5"],
                    "dhash": item["dhash"],
                    "cluster_id": item["cluster_id"],
                })
        for c in clusters_by_class[label]:
            if len(c) > 1:
                assigned_split = next(s for s, its in parts.items() if c[0] in its)
                stats["near_duplicate_groups"].append({
                    "cluster_id": c[0]["cluster_id"],
                    "label": label,
                    "split": assigned_split,
                    "files": [it["path"].name for it in c],
                })

    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "label", "file", "md5", "dhash", "cluster_id"])
        writer.writeheader()
        writer.writerows(manifest)

    split_counts = {}
    for label in labels:
        split_counts[label] = {
            s: sum(1 for m in manifest if m["label"] == label and m["split"] == s)
            for s in ("train", "val", "test")
        }
    stats["split_counts"] = split_counts
    stats["total_copied"] = len(manifest)
    stats["total_clusters"] = cluster_counter
    stats["multi_image_clusters"] = len(stats["near_duplicate_groups"])
    (out / "prep_report.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(f"{'class':<12}{'train':>7}{'val':>7}{'test':>7}")
    for label in labels:
        counts = [sum(m["label"] == label and m["split"] == s for m in manifest) for s in ("train", "val", "test")]
        print(f"{label:<12}" + "".join(f"{c:>7}" for c in counts))
    print(
        f"Total copied: {len(manifest)} across {cluster_counter} clusters "
        f"({stats['multi_image_clusters']} near-duplicate groups)"
    )
    print(
        f"Skipped -> corrupt: {stats['skipped_corrupt']}, "
        f"TrashNet exact/near: {stats['skipped_existing_exact']}/{stats['skipped_existing_near']}, "
        f"RealWaste exact: {stats['skipped_realwaste_exact']}, "
        f"cross-class near: {stats['skipped_cross_class_near']}"
    )
    print(f"Saved to: {out}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="Folder that contains the extracted RealWaste class folders")
    parser.add_argument("--overwrite", action="store_true", help="Rebuild Data/RealWaste")
    args = parser.parse_args()
    prepare(args.source, overwrite=args.overwrite)
