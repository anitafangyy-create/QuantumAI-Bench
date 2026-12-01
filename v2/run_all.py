#!/usr/bin/env python3
"""V2.0 master runner.

Usage:
  python v2/run_all.py --stage audit
  python v2/run_all.py --stage baseline      # EXP-00 + EXP-01
  python v2/run_all.py --stage experiments   # EXP-02..05
  python v2/run_all.py --stage extended     # EXP-05 supplement, EXP-06..14
  python v2/run_all.py --stage third_source  # EXP-15 (needs build_third_source.py)
  python v2/run_all.py --stage reporting
  python v2/run_all.py --stage all
  python v2/run_all.py --only EXP02_canonicalisation
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "v2"

EXPERIMENTS = {
    "EXP00_audit": "experiments/exp00_audit.py",
    "EXP01_metrics": "experiments/exp01_metrics.py",
    "EXP02_canonicalisation": "experiments/exp02_canonicalisation.py",
    "EXP03_adaptation": "experiments/exp03_adaptation.py",
    "EXP04_cost": "experiments/exp04_cost.py",
    "EXP05_sensitivity": "experiments/exp05_sensitivity.py",
    "EXP05_supplement": "experiments/exp05_supplement_predictions.py",
    "EXP06_family_isolation": "experiments/exp06_family_isolation.py",
    "EXP07_feature_audit": "experiments/exp07_feature_audit.py",
    "EXP08_conformal": "experiments/exp08_conformal.py",
    "EXP08_supplement": "experiments/exp08_conformal_supplement.py",
    "EXP09_cost_real": "experiments/exp09_cost_real.py",
    "EXP09_timing": "experiments/exp09_cost_timing.py",
    "EXP10_ood_ci": "experiments/exp10_ood_ci.py",
    "EXP11_gap_closure": "experiments/exp11_gap_closure.py",
    "EXP12_scale_control": "experiments/exp12_scale_control.py",
    "EXP13_reliability": "experiments/exp13_physical_reliability.py",
    "EXP14_topk_regret": "experiments/exp14_topk_regret.py",
    "EXP15_third_source": "experiments/exp15_third_source.py",
}
STAGES = {
    "audit": ["EXP00_audit"],
    "baseline": ["EXP00_audit", "EXP01_metrics"],
    "experiments": ["EXP02_canonicalisation", "EXP03_adaptation",
                    "EXP04_cost", "EXP05_sensitivity"],
    "extended": ["EXP05_supplement", "EXP06_family_isolation", "EXP07_feature_audit",
                 "EXP08_conformal", "EXP08_supplement", "EXP09_cost_real", "EXP10_ood_ci",
                 "EXP11_gap_closure", "EXP12_scale_control",
                 "EXP13_reliability", "EXP14_topk_regret"],
    # Requires v2/scripts/build_third_source.py to have produced
    # processed_data/third_source_qasmbench/ (read-only side tables).
    "third_source": ["EXP15_third_source"],
}


def run(script: str) -> int:
    t0 = time.time()
    print(f"\n{'='*72}\n>>> {script}\n{'='*72}", flush=True)
    rc = subprocess.call([sys.executable, str(V2 / script)], cwd=str(ROOT))
    print(f"<<< {script} rc={rc} elapsed={time.time()-t0:.0f}s", flush=True)
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["audit", "baseline", "experiments",
                                        "extended", "third_source",
                                        "reporting", "all"],
                    default="audit")
    ap.add_argument("--only", choices=list(EXPERIMENTS), default=None)
    ap.add_argument("--stop-on-error", action="store_true")
    args = ap.parse_args()

    if args.only:
        jobs = [EXPERIMENTS[args.only]]
    elif args.stage == "all":
        jobs = list(EXPERIMENTS.values())
    elif args.stage == "reporting":
        jobs = []
    else:
        jobs = [EXPERIMENTS[k] for k in STAGES[args.stage]]

    failures = []
    for job in jobs:
        rc = run(job)
        if rc:
            failures.append((job, rc))
            if args.stop_on_error:
                break
    if args.stage in ("reporting", "all") or args.only:
        print(f"\n{'='*72}\n>>> reporting\n{'='*72}", flush=True)
        rc = subprocess.call([sys.executable, "-m", "src.reporting"], cwd=str(V2))
        if rc:
            failures.append(("reporting", rc))
    print("\n=== V2 RUN SUMMARY ===")
    if failures:
        for j, rc in failures:
            print(f"  FAILED {j} rc={rc}")
        sys.exit(1)
    print("  all requested stages completed")


if __name__ == "__main__":
    main()
