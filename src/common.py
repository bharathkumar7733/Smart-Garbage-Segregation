"""Shared helpers for data splits, perceptual deduplication, thresholds, and metrics."""

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
DEPLOYMENT_DIR = REPO_ROOT / "Deployment"
if str(DEPLOYMENT_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOYMENT_DIR))

LABELS_PATH = REPO_ROOT / "Labels.txt"
TRASHNET_TRAIN = REPO_ROOT / "Data" / "Train"
TRASHNET_TEST = REPO_ROOT / "Data" / "Test"
CURATION_MANIFEST_PATH = REPO_ROOT / "Data" / "curation_manifest.json"
REALWASTE_DIR = REPO_ROOT / "Data" / "RealWaste"
MODELS_DIR = REPO_ROOT / "models"
RESULTS_DIR = REPO_ROOT / "results"

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SEED = 42
THRESHOLDS = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)
DHASH_MAX_DIST = 4
THUMB_MAX_MAE = 10.0


def load_labels():
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def list_samples(root, labels):
    """Return a sorted list of (path, label_index) from root/<label>/ folders."""
    samples = []
    for idx, label in enumerate(labels):
        class_dir = Path(root) / label
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")
        files = sorted(p for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if not files:
            raise ValueError(f"No images found in {class_dir}")
        samples.extend((str(p), idx) for p in files)
    return samples


def file_md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def image_fingerprint(path):
    """
    Validate and decode an image with EXIF transpose, returning:
    (md5_hex, 64-bit dHash int, 16x16 RGB float32 vector, is_flat bool).
    """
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


def is_near_duplicate(fp_a, fp_b, max_dhash_dist=DHASH_MAX_DIST, max_mae=THUMB_MAX_MAE):
    """Return True if two (dhash, thumb, is_flat) tuples match closely on structure and color."""
    dhash_a, thumb_a, flat_a = fp_a
    dhash_b, thumb_b, flat_b = fp_b
    if (dhash_a ^ dhash_b).bit_count() > max_dhash_dist:
        return False
    mae = float(np.mean(np.abs(thumb_a - thumb_b)))
    if flat_a and flat_b:
        return mae <= 1.0
    return mae <= max_mae


def _cluster_near_duplicates(paths):
    """Group image paths by perceptual near-duplicate similarity using Union-Find."""
    fps = []
    for p in paths:
        _, dhash, thumb, is_flat = image_fingerprint(p)
        fps.append((dhash, thumb, is_flat))

    n = len(paths)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        fp_i = fps[i]
        for j in range(i + 1, n):
            if is_near_duplicate(fp_i, fps[j]):
                union(i, j)

    groups = [find(i) for i in range(n)]
    counts = Counter(groups)
    n_multi = sum(1 for c in counts.values() if c > 1)
    return groups, fps, n_multi


def find_cross_class_md5_duplicates(samples, labels):
    """
    Inspect exact MD5 duplicates across different labels.
    Returns (excluded_paths_set, list_of_conflict_groups).
    """
    by_md5 = defaultdict(list)
    for path, label_idx in samples:
        by_md5[file_md5(path)].append((path, label_idx))

    excluded_paths = set()
    conflicts = []
    for digest, items in sorted(by_md5.items()):
        distinct_labels = {lbl for _, lbl in items}
        if len(distinct_labels) > 1:
            conflicts.append({
                "md5": digest,
                "items": [{"path": p, "label": labels[lbl]} for p, lbl in items],
            })
            for p, _ in items:
                excluded_paths.add(p)
    return excluded_paths, conflicts


def load_curation_exclusions(manifest_path=CURATION_MANIFEST_PATH, repo_root=REPO_ROOT):
    """
    Load approved cross-class duplicate exclusions from Data/curation_manifest.json.
    Original files remain untouched on disk; excluded copies are skipped in splits.
    Returns (excluded_abs_paths_map, retained_abs_paths_map).
    """
    if manifest_path is None or not Path(manifest_path).exists():
        return {}, {}
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    excluded = {}
    retained = {}
    for entry in payload.get("resolutions", []):
        ex = entry["exclude"]
        ret = entry["retain"]
        ex_abs = str((Path(repo_root) / ex["relative_path"]).resolve())
        ret_abs = str((Path(repo_root) / ret["relative_path"]).resolve())
        excluded[ex_abs] = {
            "pair_id": entry.get("pair_id"),
            "relative_path": ex["relative_path"],
            "original_label": ex["original_label"],
            "reason": ex.get("reason", ""),
        }
        retained[ret_abs] = {
            "pair_id": entry.get("pair_id"),
            "relative_path": ret["relative_path"],
            "label": ret["label"],
        }
    return excluded, retained


def build_splits_with_report(
    data,
    labels,
    trashnet_dir=TRASHNET_TRAIN,
    realwaste_dir=REALWASTE_DIR,
    exclude_cross_class_dupes=True,
    curation_manifest_path=CURATION_MANIFEST_PATH,
):
    """
    Return (train_samples, val_samples, report_dict).

    TrashNet: deterministic cluster-grouped stratified 80/20 split of Data/Train.
    Applies approved exclusions from Data/curation_manifest.json, excludes any
    remaining unresolved cross-class duplicates, groups perceptual near-duplicates
    via StratifiedGroupKFold so related images cannot cross train/val, and enforces
    zero path, MD5, or near-duplicate cluster overlap.
    Combined: TrashNet split plus prepared RealWaste train/val folders.
    Test folders are never read here.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    if data not in ("trashnet", "combined"):
        raise ValueError(f"Unknown data option: {data}")

    samples = list_samples(trashnet_dir, labels)

    curated_exclusions = []
    curated_retained = []
    remaining = samples
    if Path(trashnet_dir).resolve() == TRASHNET_TRAIN.resolve():
        ex_map, ret_map = load_curation_exclusions(curation_manifest_path)
        if ex_map:
            kept = []
            for p, y in samples:
                resolved = str(Path(p).resolve())
                if resolved in ex_map:
                    curated_exclusions.append(ex_map[resolved])
                    continue
                if resolved in ret_map:
                    curated_retained.append(ret_map[resolved])
                kept.append((p, y))
            remaining = kept

    unresolved_paths, conflicts = find_cross_class_md5_duplicates(remaining, labels)
    if exclude_cross_class_dupes and unresolved_paths:
        filtered = [(p, y) for p, y in remaining if p not in unresolved_paths]
        unresolved_count = len(unresolved_paths)
    else:
        filtered = remaining
        unresolved_count = 0

    filtered_paths = [p for p, _ in filtered]
    filtered_labels = [y for _, y in filtered]
    groups, tn_fps, tn_multi_groups = _cluster_near_duplicates(filtered_paths)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, val_idx = next(sgkf.split(filtered_paths, filtered_labels, groups))
    train = [filtered[i] for i in train_idx]
    val = [filtered[i] for i in val_idx]

    train_groups = {groups[i] for i in train_idx}
    val_groups = {groups[i] for i in val_idx}
    if train_groups & val_groups:
        raise RuntimeError("Near-duplicate cluster leaked between TrashNet train and val")

    rw_train_count = 0
    rw_val_count = 0
    if data == "combined":
        rw_train = list_samples(Path(realwaste_dir) / "train", labels)
        rw_val = list_samples(Path(realwaste_dir) / "val", labels)
        rw_train_count = len(rw_train)
        rw_val_count = len(rw_val)

        # Verify RealWaste manifest clusters do not overlap between train and val
        manifest_path = Path(realwaste_dir) / "manifest.csv"
        if manifest_path.exists():
            import csv
            with open(manifest_path, "r", encoding="utf-8") as f:
                rw_rows = list(csv.DictReader(f))
            rw_tr_clusters = {r["cluster_id"] for r in rw_rows if r["split"] == "train"}
            rw_va_clusters = {r["cluster_id"] for r in rw_rows if r["split"] == "val"}
            if rw_tr_clusters & rw_va_clusters:
                raise RuntimeError("RealWaste near-duplicate cluster leaked between train and val")

        # Check only across TrashNet vs RealWaste pairs (TrashNet and RealWaste are each
        # already cluster-verified internally).
        rw_tr_fps = [image_fingerprint(p)[1:] for p, _ in rw_train]
        rw_va_fps = [image_fingerprint(p)[1:] for p, _ in rw_val]
        tn_tr_fps = [tn_fps[i] for i in train_idx]
        tn_va_fps = [tn_fps[i] for i in val_idx]
        cross_near = 0
        for fp_a in tn_tr_fps:
            for fp_b in rw_va_fps:
                if is_near_duplicate(fp_a, fp_b):
                    cross_near += 1
        for fp_a in rw_tr_fps:
            for fp_b in tn_va_fps:
                if is_near_duplicate(fp_a, fp_b):
                    cross_near += 1
        if cross_near:
            raise RuntimeError(f"Detected {cross_near} cross-split near-duplicate pairs in combined split")

        train += rw_train
        val += rw_val

    path_overlap = {p for p, _ in train} & {p for p, _ in val}
    if path_overlap:
        raise RuntimeError(f"{len(path_overlap)} image paths appear in both train and validation")

    train_md5 = {file_md5(p) for p, _ in train}
    val_md5 = {file_md5(p) for p, _ in val}
    md5_overlap = train_md5 & val_md5
    if md5_overlap:
        raise RuntimeError(f"{len(md5_overlap)} identical file hashes appear in both train and validation")

    per_class_counts = {
        labels[i]: {
            "train": sum(1 for _, y in train if y == i),
            "val": sum(1 for _, y in val if y == i),
        }
        for i in range(len(labels))
    }

    report = {
        "curation_manifest": str(curation_manifest_path) if curated_exclusions else None,
        "curated_exclusions": curated_exclusions,
        "curated_retained": curated_retained,
        "excluded_cross_class_conflicts": conflicts,
        "excluded_file_count": len(curated_exclusions) + unresolved_count,
        "trashnet_near_duplicate_groups": tn_multi_groups,
        "realwaste_train_count": rw_train_count,
        "realwaste_val_count": rw_val_count,
        "train_count": len(train),
        "val_count": len(val),
        "per_class_counts": per_class_counts,
        "path_overlap_count": len(path_overlap),
        "md5_overlap_count": len(md5_overlap),
    }
    return train, val, report


def build_splits(data, labels, trashnet_dir=TRASHNET_TRAIN, realwaste_dir=REALWASTE_DIR):
    """Convenience wrapper returning (train_samples, val_samples)."""
    train, val, _ = build_splits_with_report(
        data, labels, trashnet_dir=trashnet_dir, realwaste_dir=realwaste_dir
    )
    return train, val


def threshold_table(confidences, correct, thresholds=THRESHOLDS):
    """For each threshold: share of images accepted and accuracy of both groups."""
    rows = []
    total = len(correct)
    for t in thresholds:
        accepted = [ok for c, ok in zip(confidences, correct) if c >= t]
        flagged = [ok for c, ok in zip(confidences, correct) if c < t]
        rows.append({
            "threshold": float(t),
            "coverage": len(accepted) / total if total else 0.0,
            "accepted_accuracy": sum(accepted) / len(accepted) if accepted else None,
            "flagged_accuracy": sum(flagged) / len(flagged) if flagged else None,
        })
    return rows


def select_validation_threshold(
    confidences,
    correct,
    thresholds=THRESHOLDS,
    target_accuracy=0.85,
    min_coverage=0.50,
):
    """
    Select an operating confidence threshold strictly from validation results.
    Picks the lowest threshold achieving accepted_accuracy >= target_accuracy
    while keeping coverage >= min_coverage; falls back to the highest
    accepted_accuracy row with coverage >= 0.30 (or max accuracy*coverage).
    """
    rows = threshold_table(confidences, correct, thresholds=thresholds)
    eligible = [
        r for r in rows
        if r["accepted_accuracy"] is not None
        and r["accepted_accuracy"] >= target_accuracy
        and r["coverage"] >= min_coverage
    ]
    if eligible:
        chosen = min(eligible, key=lambda r: r["threshold"])
        rule = f"lowest threshold with val accepted_accuracy >= {target_accuracy:.0%} and coverage >= {min_coverage:.0%}"
    else:
        viable = [r for r in rows if r["accepted_accuracy"] is not None and r["coverage"] >= 0.30]
        pool = viable if viable else [r for r in rows if r["accepted_accuracy"] is not None]
        if not pool:
            return {"threshold": 0.60, "coverage": 0.0, "accepted_accuracy": None, "flagged_accuracy": None, "selection_rule": "empty validation fallback"}
        chosen = max(pool, key=lambda r: (r["accepted_accuracy"], r["coverage"]))
        rule = "highest val accepted_accuracy with coverage >= 30% (target not jointly met)"

    return {
        "threshold": float(chosen["threshold"]),
        "coverage": float(chosen["coverage"]),
        "accepted_accuracy": chosen["accepted_accuracy"],
        "flagged_accuracy": chosen["flagged_accuracy"],
        "selection_rule": rule,
    }


def compute_metrics(y_true, y_pred, labels):
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

    ids = list(range(len(labels)))
    macro = precision_recall_fscore_support(y_true, y_pred, labels=ids, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(y_true, y_pred, labels=ids, average="weighted", zero_division=0)
    p, r, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=ids, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_f1": float(weighted[2]),
        "per_class": [
            {
                "class": name,
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(labels)
        ],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=ids).tolist(),
    }
