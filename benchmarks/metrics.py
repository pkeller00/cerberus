"""Regression metrics for Cerberus instance-segmentation outputs.

This module is format-agnostic: it loads an output into a plain in-memory
representation (`InstanceSet`) and compares two of them by detection F1
(centroid matching), mean IoU over matched instances, and type agreement.
It understands the legacy joblib `.dat` today and will gain a GeoParquet
loader in a later workstream without changing the comparison code.

All coordinates are (x, y) in processing-resolution pixels, matching the
convention used throughout the pipeline.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

# Categories Cerberus emits that carry per-instance geometry.
INSTANCE_CATEGORIES = ("Nuclei", "Gland", "Lumen")

# Default centroid-match radius per category, in processing-res pixels
# (0.5 mpp). Nuclei are small; glands/lumen are large structures.
DEFAULT_MATCH_RADIUS = {"Nuclei": 12.0, "Gland": 64.0, "Lumen": 48.0}


@dataclass
class InstanceSet:
    """A slide's instances for one category."""

    centroids: np.ndarray  # (N, 2) float, (x, y)
    contours: List[np.ndarray]  # list of (P, 2) int arrays, (x, y)
    types: np.ndarray  # (N,) int, -1 where untyped
    category: str

    def __len__(self) -> int:
        return len(self.centroids)


@dataclass
class SlideOutput:
    """All categories for one slide, plus provenance."""

    categories: Dict[str, InstanceSet] = field(default_factory=dict)
    proc_dimensions: Optional[np.ndarray] = None  # [H, W]
    source: str = ""


# --------------------------------------------------------------------------
# Loaders
# --------------------------------------------------------------------------
def _centroid_of(inst: dict) -> np.ndarray:
    if "centroid" in inst and inst["centroid"] is not None:
        return np.asarray(inst["centroid"], dtype=np.float64).reshape(2)
    cnt = np.asarray(inst["contour"], dtype=np.float64)
    return cnt.mean(axis=0)


def _slideoutput_from_dict(d: dict, source: str) -> SlideOutput:
    """Build a SlideOutput from a `.dat`-style dict (joblib or GeoParquet)."""
    out = SlideOutput(source=source)
    if d.get("proc_dimensions") is not None:
        out.proc_dimensions = np.asarray(d["proc_dimensions"])
    for cat in INSTANCE_CATEGORIES:
        if cat not in d:
            continue
        centroids, contours, types = [], [], []
        for inst in d[cat].values():
            centroids.append(_centroid_of(inst))
            contours.append(np.asarray(inst["contour"], dtype=np.int32).reshape(-1, 2))
            t = inst.get("type")
            types.append(int(t) if t is not None else -1)
        out.categories[cat] = InstanceSet(
            centroids=np.asarray(centroids, dtype=np.float64).reshape(-1, 2),
            contours=contours,
            types=np.asarray(types, dtype=np.int64),
            category=cat,
        )
    return out


def load_dat(path: str) -> SlideOutput:
    """Load the legacy joblib `.dat` dict output."""
    import joblib

    return _slideoutput_from_dict(joblib.load(path), path)


def load_geoparquet(path: str) -> SlideOutput:
    """Load a GeoParquet output (repo-root `misc.geoparquet`)."""
    from misc.geoparquet import read_slide

    return _slideoutput_from_dict(read_slide(path), path)


def load(path: str) -> SlideOutput:
    """Dispatch on extension."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".dat":
        return load_dat(path)
    if ext in (".parquet", ".geoparquet"):
        return load_geoparquet(path)
    raise ValueError(f"Unsupported output format: {path}")


# --------------------------------------------------------------------------
# Matching / geometry
# --------------------------------------------------------------------------
def _contour_iou(ca: np.ndarray, cb: np.ndarray) -> float:
    """IoU of two polygons given as (P, 2) int contours, via rasterisation
    in their shared bounding box. Cheap and good enough for QC."""
    import cv2

    allpts = np.concatenate([ca, cb], axis=0)
    x0, y0 = allpts.min(axis=0)
    x1, y1 = allpts.max(axis=0)
    w, h = int(x1 - x0 + 1), int(y1 - y0 + 1)
    if w <= 0 or h <= 0:
        return 0.0
    ma = np.zeros((h, w), np.uint8)
    mb = np.zeros((h, w), np.uint8)
    cv2.fillPoly(ma, [ (ca - [x0, y0]).astype(np.int32) ], 1)
    cv2.fillPoly(mb, [ (cb - [x0, y0]).astype(np.int32) ], 1)
    inter = int(np.count_nonzero(ma & mb))
    union = int(np.count_nonzero(ma | mb))
    return inter / union if union else 0.0


def match_sets(
    gold: InstanceSet, pred: InstanceSet, radius: float
) -> dict:
    """Greedy nearest-centroid matching within `radius`.

    Returns detection stats plus matched index pairs for downstream IoU/type.
    """
    from scipy.spatial import cKDTree

    ng, npred = len(gold), len(pred)
    result = {
        "n_gold": ng,
        "n_pred": npred,
        "tp": 0,
        "fp": npred,
        "fn": ng,
        "pairs": [],
    }
    if ng == 0 or npred == 0:
        return result

    tree = cKDTree(pred.centroids)
    # candidate neighbours within radius for each gold, nearest first
    dists, idxs = tree.query(gold.centroids, k=min(5, npred), distance_upper_bound=radius)
    dists = np.atleast_2d(dists.T).T
    idxs = np.atleast_2d(idxs.T).T

    order = np.argsort(dists[:, 0])  # resolve closest gold first
    used_pred = np.zeros(npred, dtype=bool)
    pairs = []
    for gi in order:
        for k in range(idxs.shape[1]):
            pj = idxs[gi, k]
            if pj >= npred or not np.isfinite(dists[gi, k]):
                continue
            if not used_pred[pj]:
                used_pred[pj] = True
                pairs.append((int(gi), int(pj), float(dists[gi, k])))
                break

    tp = len(pairs)
    result.update(tp=tp, fp=npred - tp, fn=ng - tp, pairs=pairs)
    return result


def _f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return (2 * tp / denom) if denom else 1.0


def compare(
    gold: SlideOutput,
    pred: SlideOutput,
    radii: Optional[Dict[str, float]] = None,
    iou_sample: int = 2000,
) -> dict:
    """Full drift report between two slide outputs."""
    radii = radii or DEFAULT_MATCH_RADIUS
    rng = np.random.default_rng(0)
    report = {"categories": {}}
    for cat in INSTANCE_CATEGORIES:
        g = gold.categories.get(cat)
        p = pred.categories.get(cat)
        if g is None and p is None:
            continue
        g = g or InstanceSet(np.empty((0, 2)), [], np.empty(0, int), cat)
        p = p or InstanceSet(np.empty((0, 2)), [], np.empty(0, int), cat)
        m = match_sets(g, p, radii.get(cat, 16.0))
        f1 = _f1(m["tp"], m["fp"], m["fn"])

        # IoU + type agreement on a random sample of matches
        pairs = m["pairs"]
        if len(pairs) > iou_sample:
            pairs = [pairs[i] for i in rng.choice(len(pairs), iou_sample, replace=False)]
        ious, type_hits, type_total = [], 0, 0
        for gi, pj, _ in pairs:
            ious.append(_contour_iou(g.contours[gi], p.contours[pj]))
            if g.types[gi] >= 0 and p.types[pj] >= 0:
                type_total += 1
                type_hits += int(g.types[gi] == p.types[pj])
        report["categories"][cat] = {
            "n_gold": m["n_gold"],
            "n_pred": m["n_pred"],
            "count_ratio": (m["n_pred"] / m["n_gold"]) if m["n_gold"] else None,
            "detection_f1": round(f1, 4),
            "mean_iou_matched": round(float(np.mean(ious)), 4) if ious else None,
            "type_agreement": round(type_hits / type_total, 4) if type_total else None,
        }
    return report


def summarize(out: SlideOutput) -> dict:
    """Counts and type histograms for a single output."""
    import collections

    s = {"proc_dimensions": None if out.proc_dimensions is None else out.proc_dimensions.tolist()}
    for cat, iset in out.categories.items():
        s[cat] = {
            "count": len(iset),
            "type_hist": dict(collections.Counter(int(t) for t in iset.types)),
        }
    return s
