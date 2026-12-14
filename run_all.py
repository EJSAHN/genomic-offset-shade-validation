#!/usr/bin/env python3
"""Deterministic end-to-end runner for the Ugandan robusta coffee genomic-offset
shade-optimization validation pipeline.

Usage:
  python -B run_all.py --mode full --with-figures            # Download raw sources + run full pipeline
  python -B run_all.py --mode offline-replay --with-figures  # Replay from staged processed inputs (0 network calls)
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
TMP = BASE / "_tmp_cache"
TMP.mkdir(parents=True, exist_ok=True)


def run_step(script_rel: str) -> None:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONHASHSEED"] = "0"
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        env[k] = "1"
    env["TEMP"] = str(TMP)
    env["TMP"] = str(TMP)
    env["MPLCONFIGDIR"] = str(TMP / "mpl")
    cmd = [sys.executable, "-B", "-u", str(BASE / script_rel)]
    print(f"\n>>> Running {script_rel} ...", flush=True)
    p = subprocess.run(cmd, env=env)
    if p.returncode != 0:
        raise SystemExit(f"Step failed ({p.returncode}): {script_rel}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "offline-replay"], default="offline-replay")
    ap.add_argument("--skip-step02", action="store_true", help="Reuse processed NPZ inputs and skip Step 02")
    ap.add_argument("--skip-step03", action="store_true", help="Reuse Step 03 outputs and run Steps 04, 04b, and figures")
    ap.add_argument("--with-figures", action="store_true")
    args = ap.parse_args()

    if args.mode == "full":
        run_step("code/01_fetch_sources.py")
    if not args.skip_step02:
        if args.mode == "full" or (BASE / "data" / "raw" / "source_manifest.json").exists():
            run_step("code/02_harmonize_and_microclimate.py")
        else:
            print(">>> Offline-replay mode: using staged data/processed/ inputs (skipping raw fetch and harmonization).", flush=True)
    if not args.skip_step03:
        run_step("code/03_genomic_value_and_nested_cv.py")
    run_step("code/04_baseline_hydrology_and_analogue_matching.py")
    run_step("code/04b_ridge_rotation_limit.py")
    if args.with_figures and (BASE / "code" / "05_make_figures.py").exists():
        run_step("code/05_make_figures.py")
    print("\nPipeline run completed cleanly.", flush=True)


if __name__ == "__main__":
    main()
