"""Fast, dependency-light unit tests for the restructured modules.

Runs in well under a second with no WSI and no pytest::

    python tests/test_modules.py

Complements benchmarks/compare.py (end-to-end drift gate) by catching
regressions in the pure building blocks without a full inference run.
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loader.fast_instance import get_instance_info
from infer.canvas import CanvasStore, HeadSpec, default_specs
from misc.geoparquet import write_slide, read_slide


def test_fast_instance():
    inst = np.zeros((20, 20), dtype=np.int32)
    inst[2:8, 2:8] = 1      # 6x6 square
    inst[10:16, 11:17] = 2  # 6x6 square
    typ = np.zeros((20, 20), dtype=np.int32)
    typ[inst == 1] = 3
    typ[inst == 2] = 5

    info = get_instance_info(inst, typ)
    assert set(info.keys()) == {1, 2}, info.keys()

    a = info[1]
    assert a["type"] == 3, a["type"]
    assert np.allclose(a["centroid"], [4.5, 4.5], atol=0.6), a["centroid"]
    assert a["contour"].ndim == 2 and a["contour"].shape[1] == 2
    assert a["contour"].shape[0] >= 3
    # box = [x0, y0, x1, y1]
    assert a["box"][0] == 2 and a["box"][1] == 2

    b = info[2]
    assert b["type"] == 5
    assert np.allclose(b["centroid"], [13.5, 12.5], atol=0.6), b["centroid"]
    print("  fast_instance OK (2 instances, type/centroid/contour/box)")


def test_canvas_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        specs = [HeadSpec("A", "label", 1), HeadSpec("B", "prob", 2)]
        store = CanvasStore(d, (40, 40), specs)

        # full-res label head: value must round-trip exactly
        patch = np.full((10, 10, 1), 7, dtype=np.int64)
        store.place(0, [patch], [np.array([5, 5, 15, 15])])
        store.flush()
        out = store.read(0, (5, 5), (15, 15))
        assert out.shape[:2] == (10, 10), out.shape
        assert np.all(out == 7.0), np.unique(out)

        # downsampled prob head: value preserved through ds2 round-trip
        pb = np.full((10, 10, 2), 0.5, dtype=np.float32)
        store.place(1, [pb], [np.array([0, 0, 10, 10])])
        store.flush()
        ob = store.read(1, (0, 0), (10, 10))
        assert ob.shape[0] == 10 and ob.shape[1] == 10, ob.shape
        assert abs(float(ob.mean()) - 0.5) < 1e-2, ob.mean()
        assert store.downsample_of(1) == 2
    print("  canvas OK (full-res exact + ds2 prob round-trip)")


def test_default_specs():
    specs = {s.name: s for s in default_specs(
        ["Gland-INST", "Gland-TYPE", "Lumen-INST", "Patch-Class"])}
    assert specs["Gland-INST"].kind == "prob" and specs["Gland-INST"].downsample == 2
    assert specs["Gland-TYPE"].kind == "label"
    assert specs["Lumen-INST"].downsample == 1  # full-res lumen
    assert specs["Patch-Class"].kind == "label" and specs["Patch-Class"].downsample == 4
    print("  default_specs OK (kinds + downsamples)")


def test_geoparquet_roundtrip():
    contour = np.array([[1, 1], [1, 5], [5, 5], [5, 1]], dtype=np.int32)
    slide = {
        "Nuclei": {
            "a": {"box": np.array([1, 1, 5, 5]), "centroid": np.array([3.0, 3.0]),
                  "contour": contour, "type": 2, "prob": 0.9},
        },
        "Gland": {
            "g1": {"box": np.array([10, 10, 20, 20]), "centroid": np.array([15.0, 15.0]),
                   "contour": contour + 10, "type": 1, "type_prob": 0.8},
        },
        "Lumen": {},
        "proc_dimensions": np.array([40, 40]),
        "base_resolution": {"resolution": [0.25, 0.25], "units": "mpp"},
    }
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "s.parquet")
        write_slide(path, slide)
        assert os.path.getsize(path) > 0
        out = read_slide(path)

    assert len(out["Nuclei"]) == 1 and len(out["Gland"]) == 1
    n = out["Nuclei"]["a"]
    assert n["type"] == 2 and abs(n["prob"] - 0.9) < 1e-5
    assert list(n["box"]) == [1, 1, 5, 5]
    assert np.allclose(n["centroid"], [3.0, 3.0])
    # contour round-trips as a closed polygon's distinct vertices
    assert n["contour"].shape[1] == 2 and n["contour"].shape[0] >= 3
    g = out["Gland"]["g1"]
    assert g["type"] == 1 and abs(g["prob"] - 0.8) < 1e-5
    assert np.array_equal(out["proc_dimensions"], [40, 40])
    assert out["base_resolution"]["units"] == "mpp"
    print("  geoparquet OK (round-trip + metadata)")


if __name__ == "__main__":
    tests = [
        test_fast_instance,
        test_canvas_roundtrip,
        test_default_specs,
        test_geoparquet_roundtrip,
    ]
    for t in tests:
        print(f"{t.__name__}:")
        t()
    print(f"\nAll {len(tests)} tests passed.")
