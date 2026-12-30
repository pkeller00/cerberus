"""Compact on-disk prediction canvases.

Replaces tiatoolbox ``merge_prediction`` + full-resolution float32 whole-slide
canvases, which were the pipeline's storage blocker (tens of GB of transient
``raw.*``/``count.*`` memmaps per slide, scaling with slide area).

Three facts let us shrink this a lot without meaningfully changing results:

* Output patches do not overlap (stride == output shape), so the per-head
  ``count`` canvases are always 1 where covered and 0 elsewhere — pointless.
  Merging is pure placement; we drop the count canvases entirely.
* ``TYPE`` and ``Patch-Class`` heads are argmax class-ids -> ``uint8``;
  ``INST`` heads are probabilities -> ``float16``. (was float32 for all.)
* Gland / Lumen / Patch-Class are low-frequency structures, so their canvases
  are stored downsampled with negligible accuracy loss (nuclei stay full res).

Each head is still written as a standard ``raw.<idx>.npy`` so existing readers
that ``np.load(..., mmap_mode="r")`` a full-resolution head (the nuclei
post-proc workers) keep working. Downsampled heads must be read back through
``CanvasStore.read`` / ``read_lowres``, which handle the scale.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence

import cv2
import numpy as np


@dataclass
class HeadSpec:
    """How one model head is stored."""

    name: str
    kind: str  # "prob" (float16, interpolated) or "label" (uint8, nearest)
    downsample: int = 1

    @property
    def dtype(self):
        return np.float16 if self.kind == "prob" else np.uint8

    @property
    def interp(self):
        return cv2.INTER_AREA if self.kind == "prob" else cv2.INTER_NEAREST

    @property
    def up_interp(self):
        return cv2.INTER_LINEAR if self.kind == "prob" else cv2.INTER_NEAREST


def default_specs(head_names: Sequence[str], downsample: Dict[str, int] | None = None) -> List[HeadSpec]:
    """Infer per-head storage from head names.

    INST -> probabilities; TYPE / Patch-Class -> class-id labels. Low-frequency
    heads default to downsampled storage.
    """
    # Lumen are small structures, so they are kept full resolution; glands are
    # large and patch-class is coarse, so those are stored downsampled.
    ds = {"Gland-INST": 2, "Gland-TYPE": 2, "Lumen-INST": 1, "Patch-Class": 4}
    if downsample:
        ds.update(downsample)
    specs = []
    for name in head_names:
        kind = "label" if ("TYPE" in name or name == "Patch-Class") else "prob"
        specs.append(HeadSpec(name=name, kind=kind, downsample=int(ds.get(name, 1))))
    return specs


class CanvasStore:
    """Writes/reads per-head prediction canvases under ``cache_path``."""

    def __init__(self, cache_path: str, proc_shape_hw, specs: List[HeadSpec]):
        self.cache_path = cache_path
        self.proc_h, self.proc_w = int(proc_shape_hw[0]), int(proc_shape_hw[1])
        self.specs = specs
        self._canvas: Dict[int, np.memmap] = {}

    def path(self, head_idx: int) -> str:
        return f"{self.cache_path}/raw.{head_idx}.npy"

    def _ensure(self, head_idx: int, channels: int) -> np.memmap:
        if head_idx in self._canvas:
            return self._canvas[head_idx]
        spec = self.specs[head_idx]
        ds = spec.downsample
        h = math.ceil(self.proc_h / ds)
        w = math.ceil(self.proc_w / ds)
        mm = np.lib.format.open_memmap(
            self.path(head_idx), mode="w+", dtype=spec.dtype, shape=(h, w, channels)
        )
        mm[:] = 0
        self._canvas[head_idx] = mm
        return mm

    def place(self, head_idx: int, patches: List[np.ndarray], locations: Sequence[np.ndarray]):
        """Place a batch of patch outputs (HWC) at their WSI output bounds."""
        if len(patches) == 0:
            return
        spec = self.specs[head_idx]
        ds = spec.downsample
        first = patches[0]
        channels = first.shape[-1] if first.ndim == 3 else 1
        mm = self._ensure(head_idx, channels)
        ch, cw = mm.shape[0], mm.shape[1]

        for patch, loc in zip(patches, locations):
            x0, y0, x1, y1 = (int(v) for v in loc)
            if patch.ndim == 2:
                patch = patch[..., None]
            if ds > 1:
                nw, nh = max(1, (x1 - x0) // ds), max(1, (y1 - y0) // ds)
                # cv2.resize needs a supported dtype; argmax label patches are
                # int64. float32 + NEAREST preserves integer class ids exactly.
                patch = cv2.resize(
                    patch.astype(np.float32), (nw, nh), interpolation=spec.interp
                )
                if patch.ndim == 2:
                    patch = patch[..., None]
            px0, py0 = x0 // ds, y0 // ds
            ph, pw = patch.shape[0], patch.shape[1]
            px1, py1 = min(px0 + pw, cw), min(py0 + ph, ch)
            if px1 <= px0 or py1 <= py0:
                continue
            mm[py0:py1, px0:px1, :] = patch[: py1 - py0, : px1 - px0, :].astype(spec.dtype)

    def flush(self):
        for mm in self._canvas.values():
            mm.flush()

    def read(self, head_idx: int, tl, br) -> np.ndarray:
        """Read a full-resolution float32 region [tl=(x0,y0), br=(x1,y1))."""
        spec = self.specs[head_idx]
        ds = spec.downsample
        x0, y0 = int(tl[0]), int(tl[1])
        x1, y1 = int(br[0]), int(br[1])
        mm = np.load(self.path(head_idx), mmap_mode="r")
        sx0, sy0 = x0 // ds, y0 // ds
        sx1, sy1 = math.ceil(x1 / ds), math.ceil(y1 / ds)
        sub = np.asarray(mm[sy0:sy1, sx0:sx1]).astype(np.float32)
        if ds == 1:
            return sub
        tw, th = x1 - x0, y1 - y0
        out = cv2.resize(sub, (tw, th), interpolation=spec.up_interp)
        if out.ndim == 2:
            out = out[..., None]
        return out

    def read_lowres(self, head_idx: int) -> np.ndarray:
        """Return a head's stored (possibly downsampled) canvas as-is."""
        return np.asarray(np.load(self.path(head_idx), mmap_mode="r"))

    def downsample_of(self, head_idx: int) -> int:
        return self.specs[head_idx].downsample
