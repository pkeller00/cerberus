"""Benchmarks and regression harness for the Cerberus inference pipeline.

Run as modules, e.g.:
    python -m benchmarks.compare GOLD.dat PRED.dat
    python -m benchmarks.snapshot OUTPUT.dat -o golden/example.json
    python -m benchmarks.profile_run --input-dir ... --model ...
"""
