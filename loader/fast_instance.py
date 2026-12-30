"""Fast instance-information extraction.

Drop-in replacement for the per-instance ``pred_inst == inst_id`` scans used by
``tiatoolbox ... HoVerNet.get_instance_info`` and ``loader.postproc`` helpers.
Those scan the whole tile once *per instance* (O(n_inst x tile_pixels)), which
dominates post-processing on dense nuclei tiles. Here we call
``scipy.ndimage.find_objects`` once to get every instance's bounding box in a
single pass, then do moments / contour / type-vote only inside each small crop.

Output is kept compatible with the original (same keys and coordinate
conventions): box = [x_min, y_min, x_max, y_max] (max exclusive), centroid =
[x, y], contour = (P, 2) int32 in (x, y), plus ``type`` and ``prob`` when a
type map is given. Tiny numeric drift is possible only in rare type-vote ties.
"""
from __future__ import annotations

from typing import Dict, Optional

import cv2
import numpy as np
from scipy.ndimage import find_objects


def get_instance_info(
    pred_inst: np.ndarray, pred_type: Optional[np.ndarray] = None
) -> Dict[int, dict]:
    """Collect per-instance geometry (and type) from a labelled map.

    Args:
        pred_inst: (H, W) integer label map, 0 = background.
        pred_type: optional (H, W) integer type map aligned with ``pred_inst``.

    Returns:
        dict keyed by instance id -> {box, centroid, contour, type, prob}.
    """
    pred_inst = np.ascontiguousarray(pred_inst)
    if pred_inst.dtype not in (np.int32, np.int64):
        pred_inst = pred_inst.astype(np.int32)
    if pred_type is not None:
        pred_type = np.squeeze(pred_type)

    # One pass: bounding-box slice for every label (index == label - 1).
    slices = find_objects(pred_inst)

    inst_info_dict: Dict[int, dict] = {}
    for lab0, sl in enumerate(slices):
        if sl is None:
            continue
        inst_id = lab0 + 1
        ys, xs = sl
        y0, x0 = int(ys.start), int(xs.start)

        mask = (pred_inst[sl] == inst_id).astype(np.uint8)
        contours = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not contours:
            continue
        contour = np.squeeze(contours[0].astype(np.int32))
        # < 3 points is not a usable contour (artifact); also guard odd shapes
        if contour.ndim != 2 or contour.shape[0] < 3:
            continue

        moment = cv2.moments(mask)
        if moment["m00"] == 0:
            continue

        contour[:, 0] += x0
        contour[:, 1] += y0
        centroid = np.array(
            [moment["m10"] / moment["m00"] + x0, moment["m01"] / moment["m00"] + y0]
        )
        box = np.array([x0, y0, int(xs.stop), int(ys.stop)])

        info = {"box": box, "centroid": centroid, "contour": contour,
                "type": None, "prob": None}

        if pred_type is not None:
            type_pixels = pred_type[sl][mask.astype(bool)]
            vals, counts = np.unique(type_pixels, return_counts=True)
            order = np.argsort(counts)[::-1]
            top = vals[order[0]]
            if top == 0 and len(vals) > 1:
                top = vals[order[1]]
            area = int(mask.sum())
            prob = counts[np.where(vals == top)[0][0]] / (area + 1.0e-6)
            info["type"] = int(top)
            info["prob"] = float(prob)

        inst_info_dict[inst_id] = info
    return inst_info_dict
