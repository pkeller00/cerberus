# Benchmarks & regression harness

Guards the efficiency restructure: every change to the inference internals must
be checked against a **golden output** for correctness drift and profiled for
cost. Small numeric drift is acceptable; large detection/IoU/type drift is not.

Run everything with the working conda env's Python
(`/tia/lab-share/u1904706/.conda/envs/cerberus_basic/bin/python`), from the repo
root, as modules.

## Snapshot a reference summary (small, committable)
```
python -m benchmarks.snapshot OUTPUT.dat -o benchmarks/golden/<slide>.json
```
Writes per-category counts and type histograms. The full output stays on disk.

## Compare an output against the golden
```
python -m benchmarks.compare GOLD.dat PRED.dat --json report.json --strict
```
Reports, per category (Nuclei / Gland / Lumen):
- `detection_f1` — greedy centroid matching within a per-category radius,
- `mean_iou_matched` — polygon IoU over matched instances (sampled),
- `type_agreement` — class agreement over matched, typed instances,
- count ratio.

`--strict` exits non-zero when drift exceeds the thresholds in `compare.py`, so
it works as a CI gate. Thresholds (F1 >= 0.97, IoU >= 0.85, type >= 0.95, count
ratio within +/-3%) encode "small drift OK".

## Profile cost (peak cache disk, RAM, phase timings)
```
python -m benchmarks.profile_run \
  --python <env python> --model MODEL_DIR \
  --input-dir DIR --output-dir DIR --cache-path DIR \
  --wsi-file-ext .svs -o benchmarks/golden/profile_<slide>.json
```
Captures `peak_cache_gib` (the transient whole-slide float32 canvases),
`peak_rss_gib`, per-phase wall time, and `postproc_over_gpu` (post-proc time /
GPU time). These are the headline numbers the restructure must drive down.

## Format-agnostic
`metrics.load()` dispatches on extension; the `.dat` loader exists today and a
GeoParquet loader is added in the I/O workstream, so `compare`/`snapshot` keep
working unchanged as the output format changes.

## Baselines
`benchmarks/golden/` holds the committed reference summaries and profile JSON
for the example slide (`R5-BIOP-17H37191-02`).
