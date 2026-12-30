"""Streamed GeoParquet I/O for Cerberus instance outputs.

Replaces the monolithic joblib ``.dat`` (a dict of every instance held in RAM
and pickled whole), which does not scale to millions of cells. Instances are
written as a columnar, compressed GeoParquet with one row per instance and a
``category`` column (Nuclei / Gland / Lumen). Geometry is stored as WKB
polygons so the file is a valid GeoParquet (readable by QGIS, geopandas,
DuckDB, ...), and slide-level metadata (dimensions, resolutions) lives in the
file schema metadata.

Writing is streamed in row-group batches via ``pyarrow.parquet.ParquetWriter``
so serialisation memory stays bounded regardless of instance count.

Coordinate convention matches the rest of the pipeline: box = [x0, y0, x1, y1],
centroid = [x, y], contour = (P, 2) in (x, y).
"""
from __future__ import annotations

import json
from typing import Dict, Iterator, List, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from shapely.geometry import Polygon
from shapely import wkb as shapely_wkb

CATEGORIES = ("Nuclei", "Gland", "Lumen")
_META_KEY = b"cerberus"
_GEO_KEY = b"geo"
_BATCH = 50_000

_SCHEMA = pa.schema(
    [
        ("category", pa.string()),
        ("uid", pa.string()),
        ("type", pa.int32()),
        ("prob", pa.float32()),
        ("box_x0", pa.int32()),
        ("box_y0", pa.int32()),
        ("box_x1", pa.int32()),
        ("box_y1", pa.int32()),
        ("cx", pa.float64()),
        ("cy", pa.float64()),
        ("geometry", pa.binary()),
    ]
)


def _geo_metadata() -> bytes:
    return json.dumps(
        {
            "version": "1.0.0",
            "primary_column": "geometry",
            "columns": {
                "geometry": {"encoding": "WKB", "geometry_types": ["Polygon"]}
            },
        }
    ).encode()


def _slide_metadata(wsi_inst_info: dict) -> bytes:
    def _as_list(v):
        return v.tolist() if isinstance(v, np.ndarray) else v

    meta = {
        k: _as_list(wsi_inst_info.get(k))
        for k in ("proc_dimensions", "base_dimensions", "proc_resolution", "base_resolution")
        if k in wsi_inst_info
    }
    # resolution dicts may carry numpy arrays
    for rk in ("proc_resolution", "base_resolution"):
        if isinstance(meta.get(rk), dict):
            meta[rk] = {kk: _as_list(vv) for kk, vv in meta[rk].items()}
    return json.dumps(meta).encode()


def _contour_to_wkb(contour) -> bytes | None:
    cnt = np.asarray(contour)
    if cnt.ndim != 2 or cnt.shape[0] < 3:
        return None
    try:
        return Polygon([(float(x), float(y)) for x, y in cnt]).wkb
    except Exception:
        return None


def _iter_rows(wsi_inst_info: dict) -> Iterator[Tuple[str, str, dict]]:
    for cat in CATEGORIES:
        insts = wsi_inst_info.get(cat)
        if not insts:
            continue
        for uid, info in insts.items():
            yield cat, str(uid), info


def write_slide(path: str, wsi_inst_info: dict) -> None:
    """Write one slide's instances to a GeoParquet file at ``path``."""
    schema = _SCHEMA.with_metadata({_META_KEY: _slide_metadata(wsi_inst_info), _GEO_KEY: _geo_metadata()})
    writer = pq.ParquetWriter(path, schema, compression="zstd")
    try:
        buf: Dict[str, list] = {name: [] for name in schema.names}
        n = 0

        def flush():
            nonlocal buf, n
            if n == 0:
                return
            writer.write_table(pa.table(buf, schema=schema))
            buf = {name: [] for name in schema.names}
            n = 0

        for cat, uid, info in _iter_rows(wsi_inst_info):
            box = np.asarray(info["box"]).reshape(-1)
            cen = np.asarray(info["centroid"]).reshape(-1)
            typ = info.get("type")
            prob = info.get("prob", info.get("type_prob"))
            buf["category"].append(cat)
            buf["uid"].append(uid)
            buf["type"].append(int(typ) if typ is not None else None)
            buf["prob"].append(float(prob) if prob is not None else None)
            buf["box_x0"].append(int(box[0]))
            buf["box_y0"].append(int(box[1]))
            buf["box_x1"].append(int(box[2]))
            buf["box_y1"].append(int(box[3]))
            buf["cx"].append(float(cen[0]))
            buf["cy"].append(float(cen[1]))
            buf["geometry"].append(_contour_to_wkb(info["contour"]))
            n += 1
            if n >= _BATCH:
                flush()
        flush()
    finally:
        writer.close()


def read_slide(path: str) -> dict:
    """Reconstruct the legacy ``.dat``-style dict from a GeoParquet file."""
    pf = pq.ParquetFile(path)
    meta = {}
    raw = pf.schema_arrow.metadata or {}
    if _META_KEY in raw:
        meta = json.loads(raw[_META_KEY])

    out: dict = {cat: {} for cat in CATEGORIES}
    for batch in pf.iter_batches():
        cols = {name: batch.column(name).to_pylist() for name in batch.schema.names}
        for i in range(batch.num_rows):
            cat = cols["category"][i]
            geom = cols["geometry"][i]
            contour = np.empty((0, 2), np.int32)
            if geom is not None:
                poly = shapely_wkb.loads(geom)
                contour = np.array(poly.exterior.coords, dtype=np.int32)[:-1]
            info = {
                "box": np.array(
                    [cols["box_x0"][i], cols["box_y0"][i], cols["box_x1"][i], cols["box_y1"][i]],
                    dtype=np.int32,
                ),
                "centroid": np.array([cols["cx"][i], cols["cy"][i]], dtype=np.float64),
                "contour": contour,
                "type": cols["type"][i],
                "prob": cols["prob"][i],
            }
            out[cat][cols["uid"][i]] = info

    for k in ("proc_dimensions", "base_dimensions"):
        if k in meta and meta[k] is not None:
            out[k] = np.asarray(meta[k])
    for k in ("proc_resolution", "base_resolution"):
        if k in meta:
            out[k] = meta[k]
    return out
