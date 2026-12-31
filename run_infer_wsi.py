"""Cerberus multi-slide WSI inference driver.

Typed, argparse-based CLI (replaces the old docopt help-string interface).
Discovers slides in an input directory, optionally shards the list across
parallel processes/GPUs, and runs inference. Settings can also come from a YAML
file via ``--config``; explicit CLI flags override the file.

Examples
--------
    # all slides in a directory, single GPU
    python run_infer_wsi.py --model /path/to/model \
        --input-dir /data/slides --output-dir /data/out --wsi-file-ext .svs

    # from a config file
    python run_infer_wsi.py --config configs/run.yml

    # shard 0 of 2 on GPU 0 (launch the other shard on GPU 1 in parallel)
    python run_infer_wsi.py --config configs/run.yml --gpu 0 --shard 0 --num-shards 2
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from dataclasses import dataclass, fields
from typing import List, Optional

import yaml

from misc.utils import rm_n_mkdir


@dataclass
class WSIRunConfig:
    """Typed configuration for a WSI inference run."""

    # required
    model: str = ""
    input_dir: str = ""
    output_dir: str = "output/"

    # I/O
    gpu: str = "0"
    cache_path: str = "cache/"
    logging_dir: str = "logging/"
    msk_dir: Optional[str] = None
    # file extension(s) of slides to process; comma-separated for several,
    # e.g. ".svs,.ndpi,.tif". Anything tiatoolbox can open is accepted.
    wsi_file_ext: str = ".svs"

    # which outputs to compute. Comma list of: nuclei, gland, lumen, patch
    # (patch == tissue-type), or "all". Only the selected heads are computed and
    # their canvases written. Dependencies: gland and patch are interlocked
    # (either pulls both); lumen pulls gland + patch; nuclei is independent.
    targets: str = "all"

    # processing
    wsi_proc_mag: float = 0.5
    batch_size: int = 30
    nr_inference_workers: int = 4
    nr_post_proc_workers: int = 6
    tile_shape: int = 2048
    chunk_shape: int = 15000
    ambiguous_size: int = 64
    patch_input_shape: int = 448
    patch_output_shape: int = 144

    # outputs
    save_thumb: bool = False
    save_mask: bool = False

    # sharding: split the discovered slide list into ``num_shards`` contiguous
    # pieces and process only ``shard`` (0-based). Default = all slides in one
    # process. Launch one process per shard (one per GPU) to parallelise.
    shard: int = 0
    num_shards: int = 1

    def validate(self) -> None:
        if not self.model:
            raise SystemExit("error: --model is required")
        if not self.input_dir:
            raise SystemExit("error: --input-dir is required")
        if self.num_shards < 1:
            raise SystemExit("error: --num-shards must be >= 1")
        if not (0 <= self.shard < self.num_shards):
            raise SystemExit("error: --shard must be in [0, num_shards)")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Cerberus multi-slide WSI inference.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    d = WSIRunConfig()
    p.add_argument("--config", help="YAML config file; CLI flags override it.")
    p.add_argument("--model", help="Path to the saved model checkpoint directory.")
    p.add_argument("--input-dir", help="Directory of slides (not nested).")
    p.add_argument("--output-dir", default=None, help=f"Output directory. [{d.output_dir}]")
    p.add_argument("--gpu", default=None, help=f"CUDA_VISIBLE_DEVICES value. [{d.gpu}]")
    p.add_argument("--cache-path", default=None, help="Scratch/cache dir (fast SSD).")
    p.add_argument("--logging-dir", default=None, help="Per-slide log directory.")
    p.add_argument("--msk-dir", default=None, help="Optional tissue-mask directory.")
    p.add_argument("--wsi-file-ext", default=None,
                   help="Slide extension(s), comma-separated for several.")
    p.add_argument("--targets", default=None,
                   help="Outputs to compute: nuclei,gland,lumen,patch or 'all'.")
    p.add_argument("--wsi-proc-mag", type=float, default=None, help="Processing mpp.")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--nr-inference-workers", type=int, default=None)
    p.add_argument("--nr-post-proc-workers", type=int, default=None)
    p.add_argument("--tile-shape", type=int, default=None)
    p.add_argument("--chunk-shape", type=int, default=None)
    p.add_argument("--ambiguous-size", type=int, default=None)
    p.add_argument("--patch-input-shape", type=int, default=None)
    p.add_argument("--patch-output-shape", type=int, default=None)
    p.add_argument("--save-thumb", action="store_true", default=None,
                   help="Save slide thumbnails.")
    p.add_argument("--save-mask", action="store_true", default=None,
                   help="Save tissue masks.")
    p.add_argument("--shard", type=int, default=None, help="This shard index (0-based).")
    p.add_argument("--num-shards", type=int, default=None, help="Total number of shards.")
    return p


def load_config(argv: Optional[List[str]] = None) -> WSIRunConfig:
    """Resolve config from (defaults < YAML file < CLI flags)."""
    args = _build_parser().parse_args(argv)
    valid = {f.name for f in fields(WSIRunConfig)}
    values: dict = {}

    if args.config:
        with open(args.config) as fptr:
            file_cfg = yaml.full_load(fptr) or {}
        unknown = set(file_cfg) - valid
        if unknown:
            raise SystemExit(f"error: unknown config keys: {sorted(unknown)}")
        values.update(file_cfg)

    # CLI flags: argparse stores dashes as underscores; None means "not given"
    for key, val in vars(args).items():
        if key == "config" or val is None:
            continue
        if key in valid:
            values[key] = val

    cfg = WSIRunConfig(**values)
    cfg.validate()
    return cfg


# each model task (considered_tasks name) belongs to one user-facing group
_TASK_GROUP = {
    "Nuclei": "nuclei",
    "Nuclei#TYPE": "nuclei",
    "Gland": "gland",
    "Gland#TYPE": "gland",
    "Lumen": "lumen",
    "Patch-Class": "patch",
}
_TARGET_ALIASES = {
    "tissue-type": "patch", "tissue_type": "patch", "tissuetype": "patch",
    "patch-class": "patch", "patchclass": "patch",
}
_VALID_TARGETS = {"nuclei", "gland", "lumen", "patch"}


def expand_targets(targets_str: str, available: List[str]) -> List[str]:
    """Resolve a --targets string to a subset of ``available`` considered_tasks.

    Dependencies: gland and patch are interlocked; lumen pulls gland + patch;
    nuclei is independent. Order follows ``available`` (kept consistent between
    the model build and the per-head prediction order).
    """
    tokens = {t.strip().lower() for t in targets_str.split(",") if t.strip()}
    if not tokens or "all" in tokens:
        return list(available)

    groups = {_TARGET_ALIASES.get(t, t) for t in tokens}
    unknown = groups - _VALID_TARGETS
    if unknown:
        raise SystemExit(
            f"error: unknown --targets {sorted(unknown)}; "
            f"choose from {sorted(_VALID_TARGETS)} or 'all'"
        )
    # dependency expansion
    if "lumen" in groups:
        groups |= {"gland", "patch"}
    if groups & {"gland", "patch"}:  # interlocked
        groups |= {"gland", "patch"}

    selected = [t for t in available if _TASK_GROUP.get(t) in groups]
    if not selected:
        raise SystemExit("error: --targets selected no computable head")
    return selected


def discover_slides(cfg: WSIRunConfig) -> tuple[list, list]:
    """Return (wsi_paths, mask_paths) after extension and shard filtering."""
    exts = [e.strip() for e in cfg.wsi_file_ext.split(",") if e.strip()]
    paths: list = []
    for ext in exts:
        paths.extend(glob.glob(os.path.join(cfg.input_dir, f"*{ext}")))
    paths = sorted(set(paths))

    wsi_list, mask_list = [], []
    for wsi_path in paths:
        if not cfg.msk_dir:
            wsi_list.append(wsi_path)
            mask_list.append(None)
            continue
        # match a mask named like the slide (minus its extension) + .png
        stem = os.path.basename(wsi_path)
        for ext in exts:
            if stem.endswith(ext):
                stem = stem[: -len(ext)]
                break
        mask_path = os.path.join(cfg.msk_dir, stem + ".png")
        if os.path.isfile(mask_path):
            wsi_list.append(wsi_path)
            mask_list.append(mask_path)

    # contiguous shard split
    if cfg.num_shards > 1:
        shards = [wsi_list[i::cfg.num_shards] for i in range(cfg.num_shards)]
        mshards = [mask_list[i::cfg.num_shards] for i in range(cfg.num_shards)]
        wsi_list, mask_list = shards[cfg.shard], mshards[cfg.shard]
    return wsi_list, mask_list


def main(argv: Optional[List[str]] = None) -> int:
    cfg = load_config(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = cfg.gpu

    for path in (cfg.output_dir, cfg.logging_dir):
        if not os.path.exists(path):
            rm_n_mkdir(path)

    wsi_list, mask_list = discover_slides(cfg)
    if not wsi_list:
        print(f"No slides found in {cfg.input_dir} (ext={cfg.wsi_file_ext}).")
        return 1
    shard_note = f" (shard {cfg.shard}/{cfg.num_shards})" if cfg.num_shards > 1 else ""
    print(f"Number of WSIs to process{shard_note}: {len(wsi_list)}")

    # a separate cache dir per shard so parallel processes never collide
    cache_path = cfg.cache_path
    if cfg.num_shards > 1:
        cache_path = f"{cfg.cache_path.rstrip('/')}_shard{cfg.shard}"

    checkpoint_path = os.path.join(cfg.model, "weights.tar")
    with open(os.path.join(cfg.model, "settings.yml")) as fptr:
        run_paramset = yaml.full_load(fptr)

    # restrict the model to the selected heads (and their dependencies). This
    # single list drives both the decoder build and the per-head processing, so
    # unselected heads are neither computed nor stored.
    all_tasks = run_paramset["model_kwargs"]["considered_tasks"]
    selected_tasks = expand_targets(cfg.targets, all_tasks)
    run_paramset["model_kwargs"]["considered_tasks"] = selected_tasks
    print(f"Computing heads: {selected_tasks}")

    run_args = {
        "nr_inference_workers": cfg.nr_inference_workers,
        "nr_post_proc_workers": cfg.nr_post_proc_workers,
        "batch_size": cfg.batch_size,
        "input_list": wsi_list,
        "mask_list": mask_list,
        "output_dir": cfg.output_dir,
        "patch_input_shape": cfg.patch_input_shape,
        "patch_output_shape": cfg.patch_output_shape,
        "save_thumb": cfg.save_thumb,
        "save_mask": cfg.save_mask,
        "mask_dir": cfg.msk_dir,
        "msk_dir": cfg.msk_dir,
        "postproc_list": ["gland", "lumen", "nuclei", "patch-class"],
        "tile_shape": cfg.tile_shape,
        "chunk_shape": cfg.chunk_shape,
        "ambiguous_size": cfg.ambiguous_size,
        "cache_path": cache_path,
        "logging_dir": cfg.logging_dir,
        "wsi_proc_mag": cfg.wsi_proc_mag,
    }

    from infer.wsi import InferManager

    infer = InferManager(
        checkpoint_path=checkpoint_path,
        decoder_dict=run_paramset["dataset_kwargs"]["req_target_code"],
        model_args=run_paramset["model_kwargs"],
    )
    summary = infer.process_wsi_list(run_args)

    if summary is not None:
        print(
            f"\nDone. processed={summary['processed']} "
            f"skipped={summary['skipped']} failed={len(summary['failed'])}"
        )
        for name, err in summary["failed"]:
            print(f"  FAILED {name}: {err}")
        return 1 if summary["failed"] else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
