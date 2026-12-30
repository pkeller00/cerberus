"""Snapshot a slide output's summary (counts, type histograms) to JSON.

    python -m benchmarks.snapshot OUTPUT -o golden/example.json

The resulting small JSON is safe to commit as a reference; the full output
(.dat / .parquet) stays on disk and is pointed at by `compare`.
"""
from __future__ import annotations

import argparse
import json
import sys

from .metrics import load, summarize


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output")
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args(argv)

    summary = summarize(load(args.output))
    summary["_source"] = args.output
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
