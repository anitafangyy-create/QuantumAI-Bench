"""EXP-08: group-conformal intervals and conservative upper bounds (P2-1).

The physical-layer surrogate is used to screen QEC configurations; the
safety-critical failure direction is underestimation. This experiment attaches
distribution-free split-conformal intervals to the frozen EXP-05 HGB predictions
and evaluates:

  * row-level empirical interval coverage on a held-out circuit subset;
  * circuit-level *simultaneous* coverage: every configuration of a held-out
    circuit lies inside its interval;
  * worst-group coverage across factory ids;
  * interval width in dex (log10) and the underestimation rate of the
    conservative upper bound.

Conformal calibration and evaluation circuits are disjoint by ``circuit_id``.
The calibration unit is the circuit: each circuit contributes the maximum
log1p residual over its configurations, and the conformal quantile is taken
over those circuit-level scores (see ``src/conformal.py``). Both subsets
originate from EXP-05's original test split, so the model never trained on
either; the calibration split is not a fresh model holdout, which can make the
interval estimate mildly optimistic.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import V2RES, Experiment, exp_id
from src import conformal as C

EXP05_DIR = V2RES / "EXP05_sensitivity_v2_20261110"
ALPHA = 0.10  # 90% predictive intervals
CAL_FRACTION = 0.5
SEED = 42
CLIP_FLOOR = {"physical_qubits": 1.0, "runtime_seconds": 1e-9}


def run_group(g: pd.DataFrame, target: str) -> dict:
    cal, ev = C.circuit_split(g, CAL_FRACTION, SEED)

    group_scores = C.group_nonconformity(cal)
    n_cal_groups = len(group_scores)
    q = C.conformal_quantile(group_scores.to_numpy(dtype=float), ALPHA)

    y = ev.y_true.to_numpy(dtype=float)
    h = ev.y_pred.to_numpy(dtype=float)
    lo, hi = C.conformal_interval(h, q)
    rec = C.evaluate(ev, lo, hi, CLIP_FLOOR[target], worst_col="factory_id")
    rec.update({
        "n_cal_circuits": len(cal[C.GROUP_COL].unique()),
        "n_eval_circuits": rec["n_eval_circuits"],
        "n_cal_rows": len(cal), "n_eval_rows": len(ev),
        "conformal_q_log1p": q,
        "calibration_unit": "circuit_id (max residual over configurations)",
    })
    return rec


def main():
    preds_path = EXP05_DIR / "sensitivity_predictions.csv"
    ex = Experiment(
        exp_id("EXP08", "conformal"),
        {"config": {"alpha": ALPHA, "calibration_fraction": CAL_FRACTION,
                    "seed": SEED, "calibration_unit": "circuit_id"},
         "stage": "EXP-08"},
        inputs=[preds_path],
    )
    if not preds_path.exists():
        ex.log(f"missing {preds_path}; run EXP-05 first")
        ex.finalize()
        return
    d = pd.read_csv(preds_path)
    ex.log(f"loaded {len(d)} frozen hgb predictions from EXP-05")
    rows = []
    for (tier, split, target), g in d.groupby(["feature_tier", "split", "target"]):
        rec = {"feature_tier": tier, "split": split, "target": target, "model": "hgb"}
        rec.update(run_group(g, target))
        rows.append(rec)
        ex.log(f"  {tier}/{split}/{target}: row cov={rec['coverage']:.3f} "
               f"circuit cov={rec['circuit_coverage']:.3f} "
               f"worst={rec['worst_group_coverage']:.3f} "
               f"width={rec['median_interval_width_dex']:.3f} dex "
               f"point U10={rec['point_u10']:.3f} upper U10={rec['upper_bound_u10']:.3f}")
    out = pd.DataFrame(rows)
    ex.table(out, "conformal_intervals.csv")
    ex.save_metrics(
        alpha=ALPHA, calibration_fraction=CAL_FRACTION, seed=SEED,
        calibration_unit="circuit_id",
        results=out.to_dict("records"),
        caveat=("Group-conformal: one score per calibration circuit (maximum "
                "residual over its configurations); the quantile is over "
                "circuit-level scores, not configuration rows. Circuit-level "
                "simultaneous coverage and worst-factory coverage are reported "
                "alongside row coverage. Calibration/evaluation circuits are "
                "disjoint by circuit_id but both come from EXP-05's original "
                "test split; the model never trained on them, yet this is not a "
                "fresh holdout, so coverage may be mildly optimistic. Intervals "
                "are in log1p space; the conservative upper bound is "
                "expm1(log1p(pred)+q)."))
    ex.finalize()
    print("\n=== GROUP-CONFORMAL RESULTS ===")
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
