"""Run the inference pipeline on a slide while sampling cost.

Captures the headline problems the restructure targets:
  * peak bytes held in the cache directory (the "huge tmp files"),
  * peak resident RAM of the run,
  * per-phase wall time (GPU inference vs post-processing),
  * total wall time.

    python -m benchmarks.profile_run \
        --python /path/to/env/bin/python \
        --model MODEL_DIR --input-dir DIR --output-dir DIR --cache-path DIR \
        [--wsi-file-ext .svs] [--entry run_infer_wsi.py] [-o profile.json]

It shells out to the real entry script so it profiles the pipeline exactly as
run in production, and parses the phase timings the pipeline already logs.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

PHASE_PATTERNS = {
    "prep": re.compile(r"Preparing Input Output Placement: ([0-9.]+)"),
    "inference": re.compile(r"Inference Time: ([0-9.]+)"),
    "nuclei_pp": re.compile(r"Nuclei Post Proc Time: ([0-9.]+)"),
    "tissue_pp": re.compile(r"Tissue Region Post Proc Time: ([0-9.]+)"),
    "gland_lumen_pp": re.compile(r"Gland & Lumen Post Proc Time: ([0-9.]+)"),
    "overall": re.compile(r"Overall Time: ([0-9.]+)"),
}


def _dir_bytes(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def _tree_rss_kb(pid: int) -> int:
    """Sum RSS (KiB) over the process and its descendants via `ps`."""
    try:
        out = subprocess.check_output(
            ["ps", "-o", "pid=,ppid=,rss=", "-A"], text=True
        )
    except Exception:
        return 0
    children = {}
    rss = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        p, pp, r = (int(x) for x in parts)
        children.setdefault(pp, []).append(p)
        rss[p] = r
    seen, stack, total = set(), [pid], 0
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        total += rss.get(p, 0)
        stack.extend(children.get(p, []))
    return total


def _sampler(proc: subprocess.Popen, cache_path: str, peaks: dict, stop: threading.Event):
    while not stop.is_set():
        peaks["cache_bytes"] = max(peaks["cache_bytes"], _dir_bytes(cache_path))
        peaks["rss_kb"] = max(peaks["rss_kb"], _tree_rss_kb(proc.pid))
        stop.wait(2.0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--python", default="python")
    ap.add_argument("--entry", default="run_infer_wsi.py")
    ap.add_argument("--model", required=True)
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--cache-path", required=True)
    ap.add_argument("--wsi-file-ext", default=".svs")
    ap.add_argument("--batch-size", default="32")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--logging-dir", default=None)
    ap.add_argument("-o", "--out", default=None)
    args = ap.parse_args(argv)

    logging_dir = args.logging_dir or os.path.join(args.output_dir, "logging")
    cache_root = args.cache_path  # entry appends the bulk idx ("1")
    sampled_cache = cache_root + "1"

    cmd = [
        args.python, args.entry,
        f"--gpu={args.gpu}", f"--batch_size={args.batch_size}",
        f"--model={args.model}", f"--input_dir={args.input_dir}",
        f"--output_dir={args.output_dir}", f"--cache_path={cache_root}",
        f"--logging_dir={logging_dir}", f"--wsi_file_ext={args.wsi_file_ext}",
        "--save_thumb",
    ]
    print("running:", " ".join(cmd))

    peaks = {"cache_bytes": 0, "rss_kb": 0}
    stop = threading.Event()
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    th = threading.Thread(target=_sampler, args=(proc, sampled_cache, peaks, stop), daemon=True)
    th.start()
    log_lines = []
    for line in proc.stdout:
        log_lines.append(line)
    proc.wait()
    stop.set()
    th.join()
    wall = time.perf_counter() - t0

    text = "".join(log_lines)
    phases = {}
    for name, pat in PHASE_PATTERNS.items():
        m = pat.search(text)
        phases[name] = float(m.group(1)) if m else None

    result = {
        "wall_seconds": round(wall, 1),
        "exit_code": proc.returncode,
        "phase_seconds": phases,
        "peak_cache_gib": round(peaks["cache_bytes"] / 2**30, 3),
        "peak_rss_gib": round(peaks["rss_kb"] / 2**20, 3),
        "cmd": cmd,
    }
    pp = sum(v for k, v in phases.items() if v and k.endswith("_pp"))
    if phases.get("inference"):
        result["postproc_over_gpu"] = round(pp / phases["inference"], 2)

    print(json.dumps({k: v for k, v in result.items() if k != "cmd"}, indent=2))
    out = args.out or os.path.join(args.output_dir, "profile.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"wrote {out}")
    return 0 if proc.returncode == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
