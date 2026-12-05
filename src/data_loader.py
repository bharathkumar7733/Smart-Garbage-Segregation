"""Dataset preparation, zero-leakage verification, loading, and metrics utilities for the 7-class project."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold

from src.preprocessing import IMAGE_SUFFIXES, open_image_path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "Data"
PREPARED_DIR = DATA_DIR / "prepared"
TRAIN_PREPARED_DIR = PREPARED_DIR / "train"
VAL_PREPARED_DIR = PREPARED_DIR / "validation"
TEST_PREPARED_DIR = PREPARED_DIR / "test"
TRASHNET_TRAIN = DATA_DIR / "Train"
TRASHNET_TEST = DATA_DIR / "Test"
CURATION_MANIFEST = DATA_DIR / "curation_manifest.json"
DEFAULT_REALWASTE_SOURCE = Path(r"C:\Datasets\RealWaste\extracted\RealWaste")
LABELS_FILE = ROOT / "Labels.txt"

SEED = 42
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
DHASH_MAX_DIST = 4
THUMB_MAX_MAE = 10.0
FLAT_THUMB_MAX_MAE = 1.0
DEFAULT_THRESHOLDS = [round(0.50 + 0.05 * i, 2) for i in range(9)]

REALWASTE_CLASS_MAP = {
    "cardboard": "cardboard",
    "food organics": "food",
    "glass": "glass",
    "metal": "metal",
    "paper": "paper",
    "plastic": "plastic",
    "miscellaneous trash": "trash",
}

EXCLUDED_REALWASTE_CLASSES = {"vegetation", "textile trash"}

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_RESAMPLE_LANCZOS = getattr(Image, "Resampling", Image).LANCZOS


def load_labels(labels_path: Path = LABELS_FILE) -> list[str]:
    """Return ordered class labels from Labels.txt."""
    path = Path(labels_path)
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_curation_exclusions(manifest_path: Path = CURATION_MANIFEST) -> set[str]:
    """Return normalized repo-relative paths excluded from TrashNet training."""
    path = Path(manifest_path)
    if not path.is_file():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    excluded = {
        res["exclude"]["relative_path"].replace("\\", "/").strip()
        for res in data.get("resolutions", [])
        if isinstance(res, dict) and isinstance(res.get("exclude"), dict) and res["exclude"].get("relative_path")
    }
    excluded.update(item.replace("\\", "/").strip() for item in data.get("excluded_training_files", []))
    return excluded


def _repo_rel(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def compute_fingerprint(path: Path) -> tuple[str, int, np.ndarray, bool]:
    """Compute (md5, 64-bit dhash, 16x16x3 float32 thumbnail, is_flat) for one image."""
    raw = Path(path).read_bytes()
    digest = hashlib.md5(raw).hexdigest()
    with Image.open(path) as img:
        transposed = ImageOps.exif_transpose(img).convert("RGB")
        gray = np.asarray(transposed.convert("L").resize((9, 8), _RESAMPLE_LANCZOS), dtype=np.int16)
        bits = (gray[:, 1:] > gray[:, :-1]).flatten()
        dhash = 0
        for bit in bits:
            dhash = (dhash << 1) | int(bit)
        thumb = np.asarray(transposed.resize((16, 16), _RESAMPLE_LANCZOS), dtype=np.float32)
        is_flat = bool(float(np.std(thumb)) < 1.0)
    return digest, dhash, thumb, is_flat


def _dhash_distances(anchor: int, candidates: np.ndarray) -> np.ndarray:
    xor = np.bitwise_xor(np.uint64(anchor), candidates)
    byte_view = xor.view(np.uint8).reshape(len(candidates), 8)
    return _POPCOUNT_LUT[byte_view].sum(axis=1)


def _is_pair_near_duplicate(thumb_a: np.ndarray, flat_a: bool, thumb_b: np.ndarray, flat_b: bool) -> bool:
    mae = float(np.mean(np.abs(thumb_a - thumb_b)))
    if flat_a and flat_b:
        return mae <= FLAT_THUMB_MAX_MAE
    return mae <= THUMB_MAX_MAE


def _fingerprint_worker(path: Path) -> tuple[str, int, np.ndarray, bool] | Exception:
    try:
        return compute_fingerprint(path)
    except Exception as exc:
        return exc


def _fingerprint_paths(paths: list[Path], max_workers: int = 8) -> list[tuple[str, int, np.ndarray, bool] | Exception]:
    """Compute image fingerprints concurrently across a deterministic path sequence."""
    if not paths:
        return []
    if len(paths) < 16:
        return [_fingerprint_worker(p) for p in paths]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(_fingerprint_worker, paths, chunksize=32))


def _find_matching_near_duplicate(
    dhash: int,
    thumb: np.ndarray,
    is_flat: bool,
    ref_dhashes: np.ndarray,
    ref_thumbs: np.ndarray,
    ref_flats: np.ndarray,
) -> int | None:
    """Return index of first near-duplicate match in reference arrays, or None."""
    if len(ref_dhashes) == 0:
        return None
    dists = _dhash_distances(dhash, ref_dhashes)
    hits = np.flatnonzero(dists <= DHASH_MAX_DIST)
    if len(hits) == 0:
        return None
    maes = np.mean(np.abs(ref_thumbs[hits] - thumb), axis=(1, 2, 3))
    thresholds = np.where(is_flat & ref_flats[hits], FLAT_THUMB_MAX_MAE, THUMB_MAX_MAE)
    matched = np.flatnonzero(maes <= thresholds)
    if len(matched) == 0:
        return None
    return int(hits[int(matched[0])])


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _cluster_items(items: list[dict]) -> list[list[dict]]:
    """Group items into connected near-duplicate clusters within a list."""
    n = len(items)
    if n == 0:
        return []
    if n == 1:
        return [list(items)]

    dhashes = np.array([it["dhash"] for it in items], dtype=np.uint64)
    thumbs = np.stack([it["thumb"] for it in items])
    flats = np.array([it["is_flat"] for it in items], dtype=bool)

    uf = _UnionFind(n)
    for i in range(n - 1):
        dists = _dhash_distances(int(dhashes[i]), dhashes[i + 1 :])
        rel_hits = np.flatnonzero(dists <= DHASH_MAX_DIST)
        for rel in rel_hits:
            j = i + 1 + int(rel)
            if _is_pair_near_duplicate(thumbs[i], bool(flats[i]), thumbs[j], bool(flats[j])):
                uf.union(i, j)

    grouped: dict[int, list[dict]] = defaultdict(list)
    for i, item in enumerate(items):
        grouped[uf.find(i)].append(item)
    return list(grouped.values())


def _assign_clusters_to_splits(clusters: list[list[dict]], seed: int = SEED) -> dict[str, list[dict]]:
    """Assign whole clusters into validation (~15%), test (~15%), and train (~70%)."""
    rng = random.Random(seed)
    ordered = list(clusters)
    rng.shuffle(ordered)

    total = sum(len(c) for c in ordered)
    n_val_target = round(total * VAL_FRACTION)
    n_test_target = round(total * TEST_FRACTION)
    if len(ordered) >= 3:
        n_val_target = max(1, n_val_target)
        n_test_target = max(1, n_test_target)

    val_items: list[dict] = []
    test_items: list[dict] = []
    train_items: list[dict] = []

    idx = 0
    while idx < len(ordered):
        if len(ordered) >= 3 and (len(ordered) - idx) <= 2:
            break
        if len(val_items) >= n_val_target and (len(ordered) < 3 or len(val_items) > 0):
            break
        val_items.extend(ordered[idx])
        idx += 1

    while idx < len(ordered):
        if len(ordered) >= 3 and (len(ordered) - idx) <= 1:
            break
        if len(test_items) >= n_test_target and (len(ordered) < 3 or len(test_items) > 0):
            break
        test_items.extend(ordered[idx])
        idx += 1

    while idx < len(ordered):
        train_items.extend(ordered[idx])
        idx += 1

    return {"train": train_items, "validation": val_items, "test": test_items}


def _is_excluded_path(path_str: str, exclusions_norm: set[str]) -> bool:
    norm = path_str.replace("\\", "/").lower()
    return any(norm == excl or norm.endswith(f"/{excl}") for excl in exclusions_norm)


def _scan_dir_images(folder: Path, labels: list[str], exclusions: set[str] | None = None) -> list[dict]:
    """Scan a split directory organized by class subfolders."""
    exclusions_norm = {e.replace("\\", "/").lower() for e in (exclusions or set())}
    items: list[tuple[Path, str, str]] = []
    for label in labels:
        class_dir = Path(folder) / label
        if not class_dir.is_dir():
            continue
        for p in sorted(class_dir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            rel = _repo_rel(p)
            if _is_excluded_path(rel, exclusions_norm):
                continue
            items.append((p, rel, label))

    fps = _fingerprint_paths([it[0] for it in items])
    records: list[dict] = []
    for (p, rel, label), fp in zip(items, fps):
        if isinstance(fp, Exception):
            raise fp
        digest, dhash, thumb, is_flat = fp
        records.append(
            {
                "path": p,
                "rel_path": rel,
                "label": label,
                "md5": digest,
                "dhash": dhash,
                "thumb": thumb,
                "is_flat": is_flat,
            }
        )
    return records


def _find_realwaste_class_dirs(source: Path, labels: list[str]) -> tuple[dict[str, Path], dict[str, int]]:
    """Map approved RealWaste subfolders into 7 target classes and count ignored folders."""
    found: dict[str, Path] = {}
    ignored_counts: dict[str, int] = {}

    for d in sorted(p for p in [source, *source.rglob("*")] if p.is_dir()):
        if d == source:
            continue
        raw_name = d.name.strip().lower()
        mapped = REALWASTE_CLASS_MAP.get(raw_name)
        image_count = sum(1 for c in d.iterdir() if c.is_file() and c.suffix.lower() in IMAGE_SUFFIXES)
        if mapped is None:
            if image_count > 0:
                ignored_counts[d.name] = image_count
            continue
        if mapped in found:
            raise ValueError(f"Duplicate RealWaste folder mapped to '{mapped}': {found[mapped]} and {d}")
        found[mapped] = d

    missing = [lbl for lbl in labels if lbl not in found]
    if missing:
        raise FileNotFoundError(f"Missing RealWaste folders for labels {missing} under {source}")
    return found, ignored_counts


def prepare_seven_class_dataset(
    realwaste_source: Path = DEFAULT_REALWASTE_SOURCE,
    trashnet_train_dir: Path = TRASHNET_TRAIN,
    trashnet_test_dir: Path = TRASHNET_TEST,
    curation_manifest: Path = CURATION_MANIFEST,
    output_dir: Path = PREPARED_DIR,
    labels_path: Path = LABELS_FILE,
    overwrite: bool = False,
    seed: int = SEED,
) -> dict:
    """Create unified 7-class train/validation/test splits under Data/prepared/ with zero leakage."""
    labels = load_labels(labels_path)
    if len(labels) != 7:
        raise ValueError(f"Expected 7 labels in {labels_path}, got {labels}")

    realwaste_source = Path(realwaste_source).resolve()
    trashnet_train_dir = Path(trashnet_train_dir).resolve()
    trashnet_test_dir = Path(trashnet_test_dir).resolve()
    output_dir = Path(output_dir).resolve()

    if not realwaste_source.is_dir():
        raise FileNotFoundError(f"RealWaste source folder not found: {realwaste_source}")
    if realwaste_source == output_dir or output_dir in realwaste_source.parents:
        raise ValueError("Source and output folders must be separate.")

    if output_dir.exists() and any(output_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{output_dir} already exists. Pass overwrite=True to rebuild it.")
        if not (output_dir / "manifest.csv").is_file():
            raise PermissionError(f"{output_dir} lacks manifest.csv, refusing to overwrite unknown directory.")
        shutil.rmtree(output_dir)

    exclusions = load_curation_exclusions(curation_manifest)
    trashnet_train_records = _scan_dir_images(trashnet_train_dir, labels, exclusions=exclusions) if trashnet_train_dir.is_dir() else []
    trashnet_test_records = _scan_dir_images(trashnet_test_dir, labels) if trashnet_test_dir.is_dir() else []

    # 1. Split curated TrashNet training data 80/20 via StratifiedGroupKFold over near-duplicate clusters.
    tn_split_records: dict[str, list[dict]] = {"train": [], "validation": []}
    if trashnet_train_records:
        tn_by_label: dict[str, list[dict]] = defaultdict(list)
        for rec in trashnet_train_records:
            tn_by_label[rec["label"]].append(rec)

        grouped_items: list[dict] = []
        grouped_labels: list[str] = []
        grouped_ids: list[str] = []
        cluster_idx = 0
        for label in labels:
            for cluster in _cluster_items(tn_by_label.get(label, [])):
                cid = f"tn_{label}_{cluster_idx:04d}"
                cluster_idx += 1
                for rec in cluster:
                    rec_copy = dict(rec)
                    rec_copy["source_dataset"] = "trashnet"
                    rec_copy["cluster_id"] = cid
                    grouped_items.append(rec_copy)
                    grouped_labels.append(label)
                    grouped_ids.append(cid)

        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        train_idx, val_idx = next(splitter.split(grouped_items, grouped_labels, grouped_ids))
        for i in train_idx:
            tn_split_records["train"].append(grouped_items[int(i)])
        for i in val_idx:
            tn_split_records["validation"].append(grouped_items[int(i)])

    # 2. Scan and deduplicate RealWaste against existing TrashNet train + test records.
    realwaste_dirs, ignored_counts = _find_realwaste_class_dirs(realwaste_source, labels)
    existing_records = trashnet_train_records + trashnet_test_records
    seen_md5_to_info = {r["md5"]: (r["label"], str(r["path"])) for r in existing_records}
    if existing_records:
        ex_dhashes = np.array([r["dhash"] for r in existing_records], dtype=np.uint64)
        ex_thumbs = np.stack([r["thumb"] for r in existing_records])
        ex_flats = np.array([r["is_flat"] for r in existing_records], dtype=bool)
    else:
        ex_dhashes = np.zeros((0,), dtype=np.uint64)
        ex_thumbs = np.zeros((0, 16, 16, 3), dtype=np.float32)
        ex_flats = np.zeros((0,), dtype=bool)

    stats = {
        "realwaste_source": str(realwaste_source),
        "ignored_source_classes": ignored_counts,
        "trashnet_exclusions_applied": sorted(exclusions),
        "skipped_corrupt": 0,
        "skipped_trashnet_exact": 0,
        "skipped_trashnet_near": 0,
        "skipped_realwaste_exact": 0,
        "skipped_cross_class_near": 0,
        "intra_class_near_duplicate_clusters": 0,
        "corrupt_files": [],
        "excluded_realwaste_files": [],
    }

    rw_candidates: dict[str, list[dict]] = defaultdict(list)
    for label in labels:
        paths = [
            p for p in sorted(realwaste_dirs[label].iterdir())
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        ]
        fps = _fingerprint_paths(paths)
        for p, fp in zip(paths, fps):
            if isinstance(fp, Exception):
                stats["skipped_corrupt"] += 1
                stats["corrupt_files"].append({"path": str(p), "error": str(fp)})
                continue
            digest, dhash, thumb, is_flat = fp

            if digest in seen_md5_to_info:
                prev_label, prev_path = seen_md5_to_info[digest]
                if str(realwaste_source) in prev_path:
                    stats["skipped_realwaste_exact"] += 1
                    reason = "realwaste_exact_duplicate"
                else:
                    stats["skipped_trashnet_exact"] += 1
                    reason = "trashnet_exact_duplicate"
                stats["excluded_realwaste_files"].append({"path": str(p), "reason": reason, "match": prev_path})
                continue

            match_idx = _find_matching_near_duplicate(dhash, thumb, is_flat, ex_dhashes, ex_thumbs, ex_flats)
            if match_idx is not None:
                stats["skipped_trashnet_near"] += 1
                stats["excluded_realwaste_files"].append(
                    {"path": str(p), "reason": "trashnet_near_duplicate", "match": str(existing_records[match_idx]["path"])}
                )
                continue

            seen_md5_to_info[digest] = (label, str(p))
            rw_candidates[label].append(
                {
                    "path": p,
                    "rel_path": str(p),
                    "label": label,
                    "md5": digest,
                    "dhash": dhash,
                    "thumb": thumb,
                    "is_flat": is_flat,
                    "source_dataset": "realwaste",
                }
            )

    # Check cross-class near duplicates across RealWaste candidates.
    all_rw = [item for lbl in labels for item in rw_candidates[lbl]]
    dropped_cross_ids: set[str] = set()
    if len(all_rw) > 1:
        rw_dhashes = np.array([it["dhash"] for it in all_rw], dtype=np.uint64)
        rw_thumbs = np.stack([it["thumb"] for it in all_rw])
        rw_flats = np.array([it["is_flat"] for it in all_rw], dtype=bool)
        for i in range(len(all_rw) - 1):
            if str(all_rw[i]["path"]) in dropped_cross_ids:
                continue
            dists = _dhash_distances(int(rw_dhashes[i]), rw_dhashes[i + 1 :])
            rel_hits = np.flatnonzero(dists <= DHASH_MAX_DIST)
            for rel in rel_hits:
                j = i + 1 + int(rel)
                if all_rw[i]["label"] == all_rw[j]["label"]:
                    continue
                if _is_pair_near_duplicate(rw_thumbs[i], bool(rw_flats[i]), rw_thumbs[j], bool(rw_flats[j])):
                    stats["skipped_cross_class_near"] += 1
                    dropped_cross_ids.add(str(all_rw[j]["path"]))
                    stats["excluded_realwaste_files"].append(
                        {"path": str(all_rw[j]["path"]), "reason": "cross_class_near_duplicate", "match": str(all_rw[i]["path"])}
                    )

    rw_split_records: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    rw_cluster_counter = 0
    for label in labels:
        clean_items = [it for it in rw_candidates[label] if str(it["path"]) not in dropped_cross_ids]
        clusters = _cluster_items(clean_items)
        for cluster in clusters:
            cid = f"rw_{label}_{rw_cluster_counter:04d}"
            rw_cluster_counter += 1
            if len(cluster) > 1:
                stats["intra_class_near_duplicate_clusters"] += 1
            for item in cluster:
                item["cluster_id"] = cid
        split_map = _assign_clusters_to_splits(clusters, seed=seed)
        for split_name in ("train", "validation", "test"):
            rw_split_records[split_name].extend(split_map[split_name])

    # 3. Copy files cleanly into Data/prepared/{train,validation,test}/{label}/.
    combined_splits = {
        "train": tn_split_records["train"] + rw_split_records["train"],
        "validation": tn_split_records["validation"] + rw_split_records["validation"],
        "test": rw_split_records["test"],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "validation", "test"):
        for label in labels:
            (output_dir / split_name / label).mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict] = []
    for split_name in ("train", "validation", "test"):
        used_names: dict[str, set[str]] = defaultdict(set)
        for rec in sorted(combined_splits[split_name], key=lambda x: (x["label"], x["source_dataset"], x["path"].name)):
            label = rec["label"]
            src_path: Path = rec["path"]
            prefix = f"{rec['source_dataset']}__"
            candidate_name = src_path.name if src_path.name.startswith(prefix) else f"{prefix}{src_path.name}"
            if candidate_name in used_names[label]:
                stem, suffix = Path(candidate_name).stem, Path(candidate_name).suffix
                k = 2
                while f"{stem}_{k}{suffix}" in used_names[label]:
                    k += 1
                candidate_name = f"{stem}_{k}{suffix}"
            used_names[label].add(candidate_name)

            dst_path = output_dir / split_name / label / candidate_name
            shutil.copy2(src_path, dst_path)
            manifest_rows.append(
                {
                    "split": split_name,
                    "label": label,
                    "source_dataset": rec["source_dataset"],
                    "cluster_id": rec["cluster_id"],
                    "md5": rec["md5"],
                    "relative_path": dst_path.relative_to(output_dir).as_posix(),
                    "source_path": str(src_path),
                }
            )

    with (output_dir / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "label", "source_dataset", "cluster_id", "md5", "relative_path", "source_path"],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    verification = verify_prepared_dataset(
        output_dir=output_dir,
        labels=labels,
        trashnet_test_dir=trashnet_test_dir if trashnet_test_dir.is_dir() else None,
        curation_exclusions=exclusions,
    )

    counts = {
        split_name: {label: sum(1 for r in manifest_rows if r["split"] == split_name and r["label"] == label) for label in labels}
        for split_name in ("train", "validation", "test")
    }
    split_totals = {split_name: sum(counts[split_name].values()) for split_name in ("train", "validation", "test")}

    report = {
        "labels": labels,
        "seed": seed,
        "split_totals": split_totals,
        "counts_by_split_and_class": counts,
        "dataset_breakdown": {
            "trashnet_train": len(tn_split_records["train"]),
            "trashnet_validation": len(tn_split_records["validation"]),
            "realwaste_train": len(rw_split_records["train"]),
            "realwaste_validation": len(rw_split_records["validation"]),
            "realwaste_test": len(rw_split_records["test"]),
        },
        "stats": stats,
        "verification": verification,
    }
    (output_dir / "prep_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def verify_prepared_dataset(
    output_dir: Path = PREPARED_DIR,
    labels: list[str] | None = None,
    trashnet_test_dir: Path | None = TRASHNET_TEST,
    curation_exclusions: set[str] | None = None,
) -> dict:
    """Verify image integrity and zero cross-split MD5/cluster/near-duplicate leakage."""
    labels = labels or load_labels()
    output_dir = Path(output_dir).resolve()
    curation_exclusions = curation_exclusions if curation_exclusions is not None else load_curation_exclusions()

    split_records: dict[str, list[dict]] = {}
    corrupt_files: list[dict] = []
    for split_name in ("train", "validation", "test"):
        split_dir = output_dir / split_name
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing prepared split directory: {split_dir}")
        entries: list[tuple[Path, str]] = []
        for label in labels:
            class_dir = split_dir / label
            if not class_dir.is_dir():
                raise FileNotFoundError(f"Missing class directory: {class_dir}")
            for p in sorted(class_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES:
                    entries.append((p, label))

        fps = _fingerprint_paths([e[0] for e in entries])
        recs: list[dict] = []
        for (p, label), fp in zip(entries, fps):
            if isinstance(fp, Exception):
                corrupt_files.append({"split": split_name, "path": str(p), "error": str(fp)})
                continue
            digest, dhash, thumb, is_flat = fp
            recs.append(
                {
                    "split": split_name,
                    "label": label,
                    "path": p,
                    "md5": digest,
                    "dhash": dhash,
                    "thumb": thumb,
                    "is_flat": is_flat,
                }
            )
        split_records[split_name] = recs

    if corrupt_files:
        raise RuntimeError(f"Prepared dataset contains unreadable images: {corrupt_files}")

    # Verify manifest clusters do not span multiple splits and exclusions are absent.
    manifest_path = output_dir / "manifest.csv"
    cross_split_clusters = 0
    excluded_leaks = 0
    if manifest_path.is_file():
        exclusions_norm = {e.replace("\\", "/").lower() for e in curation_exclusions}
        cluster_splits: dict[str, set[str]] = defaultdict(set)
        with manifest_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                cluster_splits[row["cluster_id"]].add(row["split"])
                if _is_excluded_path(row["source_path"], exclusions_norm):
                    excluded_leaks += 1
        cross_split_clusters = sum(1 for splits in cluster_splits.values() if len(splits) > 1)

    split_md5s = {s: {r["md5"] for r in recs} for s, recs in split_records.items()}
    md5_overlaps = {
        "train_val": len(split_md5s["train"] & split_md5s["validation"]),
        "train_test": len(split_md5s["train"] & split_md5s["test"]),
        "val_test": len(split_md5s["validation"] & split_md5s["test"]),
    }

    near_overlaps: dict[str, int] = {}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        recs_a = split_records[a]
        recs_b = split_records[b]
        count = 0
        if recs_a and recs_b:
            b_dhashes = np.array([r["dhash"] for r in recs_b], dtype=np.uint64)
            b_thumbs = np.stack([r["thumb"] for r in recs_b])
            b_flats = np.array([r["is_flat"] for r in recs_b], dtype=bool)
            for rec in recs_a:
                if _find_matching_near_duplicate(rec["dhash"], rec["thumb"], rec["is_flat"], b_dhashes, b_thumbs, b_flats) is not None:
                    count += 1
        near_overlaps[f"{a}_{b}"] = count

    trashnet_test_md5_overlap = 0
    if trashnet_test_dir is not None and Path(trashnet_test_dir).is_dir():
        tn_test_recs = _scan_dir_images(Path(trashnet_test_dir), labels)
        tn_test_md5s = {r["md5"] for r in tn_test_recs}
        all_prep_md5s = split_md5s["train"] | split_md5s["validation"] | split_md5s["test"]
        trashnet_test_md5_overlap = len(all_prep_md5s & tn_test_md5s)

    checks = {
        "corrupt_images": len(corrupt_files),
        "excluded_files_present": excluded_leaks,
        "cross_split_clusters": cross_split_clusters,
        "md5_overlaps": md5_overlaps,
        "near_duplicate_overlaps": near_overlaps,
        "trashnet_test_md5_overlap": trashnet_test_md5_overlap,
    }

    if (
        excluded_leaks > 0
        or cross_split_clusters > 0
        or any(v > 0 for v in md5_overlaps.values())
        or any(v > 0 for v in near_overlaps.values())
        or trashnet_test_md5_overlap > 0
    ):
        raise AssertionError(f"Dataset verification failed leakage checks: {checks}")
    return checks


def load_split_records(split_dir: Path, labels: list[str]) -> list[tuple[Path, int]]:
    """Return sorted (image_path, class_index) pairs for a prepared split folder."""
    split_dir = Path(split_dir)
    records: list[tuple[Path, int]] = []
    for idx, label in enumerate(labels):
        class_dir = split_dir / label
        if not class_dir.is_dir():
            continue
        for p in sorted(class_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES:
                records.append((p, idx))
    return records


def load_split_arrays(split_dir: Path, labels: list[str], preprocess_fn) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load preprocessed arrays, integer labels, and file paths for all images in a split."""
    records = load_split_records(split_dir, labels)
    if not records:
        raise ValueError(f"No images found under {split_dir} for labels {labels}")

    images: list[np.ndarray] = []
    targets: list[int] = []
    paths: list[str] = []
    for path, idx in records:
        with open_image_path(path) as img:
            images.append(preprocess_fn(img))
        targets.append(idx)
        paths.append(str(path))
    return np.stack(images), np.asarray(targets, dtype=np.int64), paths


def compute_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    labels: list[str],
    threshold: float = 0.60,
) -> dict:
    """Compute 7-class, per-class, 2-bin (degradable/non-degradable), and threshold metrics."""
    from src.bin_classifier import get_bin

    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float32)
    y_pred = np.argmax(probs, axis=1)
    confs = np.max(probs, axis=1)

    idx_range = list(range(len(labels)))
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=idx_range, zero_division=0)
    per_class = {
        labels[i]: {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(sup[i]),
        }
        for i in idx_range
    }

    cm = confusion_matrix(y_true, y_pred, labels=idx_range)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=idx_range, average="macro", zero_division=0
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=idx_range, average="weighted", zero_division=0
    )

    true_bins = [get_bin(labels[int(i)]) for i in y_true]
    pred_bins = [get_bin(labels[int(i)]) for i in y_pred]
    bin_acc = float(sum(t == p for t, p in zip(true_bins, pred_bins)) / max(1, len(true_bins)))

    accepted = confs >= threshold
    accepted_count = int(accepted.sum())
    coverage = float(accepted_count / max(1, len(y_true)))
    accepted_acc = float((y_pred[accepted] == y_true[accepted]).mean()) if accepted_count > 0 else 0.0

    return {
        "samples": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "bin_accuracy": round(bin_acc, 4),
        "mean_confidence": round(float(confs.mean()), 4),
        "threshold": round(float(threshold), 2),
        "threshold_coverage": round(coverage, 4),
        "threshold_accepted_accuracy": round(accepted_acc, 4),
        "accepted_count": accepted_count,
        "manual_check_count": int(len(y_true) - accepted_count),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


def threshold_table(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: list[float] | None = None,
) -> list[dict]:
    """Compute acceptance coverage and accuracy across candidate confidence thresholds."""
    thresholds = thresholds or DEFAULT_THRESHOLDS
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float32)
    y_pred = np.argmax(probs, axis=1)
    confs = np.max(probs, axis=1)
    n = len(y_true)

    rows: list[dict] = []
    for t in thresholds:
        mask = confs >= t
        acc_count = int(mask.sum())
        coverage = float(acc_count / max(1, n))
        accepted_acc = float((y_pred[mask] == y_true[mask]).mean()) if acc_count > 0 else 0.0
        rows.append(
            {
                "threshold": round(float(t), 2),
                "coverage": round(coverage, 4),
                "accepted_count": acc_count,
                "manual_check_count": int(n - acc_count),
                "accepted_accuracy": round(accepted_acc, 4),
            }
        )
    return rows


def select_validation_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    target_accuracy: float = 0.85,
    min_coverage: float = 0.50,
    fallback: float = 0.60,
    thresholds: list[float] | None = None,
) -> tuple[float, list[dict]]:
    """Select lowest threshold on validation achieving target accepted accuracy & coverage."""
    rows = threshold_table(y_true, probs, thresholds=thresholds)
    eligible = [r for r in rows if r["coverage"] >= min_coverage and r["accepted_accuracy"] >= target_accuracy]
    if eligible:
        return float(eligible[0]["threshold"]), rows
    covered = [r for r in rows if r["coverage"] >= min_coverage]
    if covered:
        best = max(covered, key=lambda r: (r["accepted_accuracy"], r["coverage"]))
        return float(best["threshold"]), rows
    return float(fallback), rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and verify unified 7-class Data/prepared dataset.")
    parser.add_argument("--source", type=Path, default=DEFAULT_REALWASTE_SOURCE, help="Path to RealWaste extracted folder")
    parser.add_argument("--output", type=Path, default=PREPARED_DIR, help="Output folder (default: Data/prepared)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing Data/prepared folder")
    parser.add_argument("--verify-only", action="store_true", help="Only verify an existing Data/prepared folder")
    args = parser.parse_args()

    if args.verify_only:
        checks = verify_prepared_dataset(output_dir=args.output)
        print(json.dumps({"verification": checks}, indent=2))
        return

    report = prepare_seven_class_dataset(
        realwaste_source=args.source,
        output_dir=args.output,
        overwrite=args.overwrite,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "stats"}, indent=2))
    print("Dataset prep stats summary:", {k: v for k, v in report["stats"].items() if k not in ("excluded_realwaste_files", "corrupt_files")})


if __name__ == "__main__":
    main()
