"""EXP-13: physical-resource group reliability (P1-3).

EXP-08 reports aggregate conformal coverage and the worst factory-group
coverage, but a single average can hide a low-coverage configuration
subgroup. This experiment replays the identical circuit-grouped conformal
protocol (circuit_id maximum residual, split 50/50 by disjoint circuit_id,
alpha = 0.10) over the frozen EXP-05 supplement predictions and slices the
evaluation set along the physical configuration axes that drive resource
feasibility:

  * ``physical_error_rate``      hardware physical error-rate tier
  * ``logical_error_budget``     target logical error budget tier
  * ``factory_id``               magic-state factory configuration

For every subgroup we report row coverage, simultaneous circuit coverage,
point and upper-bound U10 underestimation, interval width (dex), upper-bound
multiplier and point MdALE-clipped. The worst-case table records, per
model/target/tier/split, the subgroup with the lowest coverage, the highest
underestimation and the widest interval.

Inputs are frozen predictions only; no model is refit here. Conformal
calibration/evaluation circuits are disjoint by ``circuit_id`` but both come
from EXP-05's original test split (not a fresh holdout), so coverage may be
mildly optimistic; this caveat matches EXP-08.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import V2RES, Experiment, exp_id
from src import conformal as C
from src import metrics as M

SUPPLEMENT_GLOB = "EXP05_sensitivity_gpu_v2_*"
ALPHA = 0.10
CAL_FRACTION = 0.5
SEED = 42
GROUP_DIMS = ["physical_error_rate", "logical_error_budget", "factory_id"]
FLOOR = {"physical_qubits": 1.0, "runtime_seconds": 1e-9}


def latest_supplement() -> Path | None:
    for d in sorted(V2RES.glob(SUPPLEMENT_GLOB), reverse=True):
        p = d / "supplement_predictions.parquet"
        if p.exists():
            return p
        p = d / "supplement_predictions.csv"
        if p.exists():
            return p
    return None


def _read(p: Path) -> pd.DataFrame:
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def group_metrics(sub: pd.DataFrame, lo: np.ndarray, hi: np.ndarray,
                  floor: float) -> dict:
    rec = C.evaluate(sub, lo, hi, floor)
    rec["point_mdale_clipped"] = M.mdale_clipped(
        sub.y_true.to_numpy(dtype=float),
        sub.y_pred.to_numpy(dtype=float), floor)
    return rec


def main():
    supp = latest_supplement()
    ex = Experiment(
        exp_id("EXP13", "physical_reliability"),
        {"config": {"alpha": ALPHA, "calibration_fraction": CAL_FRACTION,
                    "seed": SEED, "calibration_unit": "circuit_id",
                    "group_dimensions": GROUP_DIMS},
         "stage": "EXP-13 physical-resource group reliability"},
        inputs=[supp] if supp else [])
    ex.require_inputs()

    d = _read(supp)
    d = d[np.isfinite(d.y_true) & np.isfinite(d.y_pred)]
    ex.log(f"loaded {len(d)} finite predictions; "
           f"models={sorted(d.model.unique())}; "
           f"targets={sorted(d.target.unique())}")

    coverage_rows, under_rows, width_rows, worst_rows = [], [], [], []
    combos = d.groupby(["feature_tier", "split", "target", "model"], sort=True)
    for (tier, split, target, model), g in combos:
        cal, ev = C.circuit_split(g, CAL_FRACTION, SEED)
        scores = C.group_nonconformity(cal)
        q = C.conformal_quantile(scores.to_numpy(dtype=float), ALPHA)
        lo, hi = C.conformal_interval(ev.y_pred.to_numpy(dtype=float), q)
        ev = ev.reset_index(drop=True)
        floor = FLOOR[target]

        overall = C.evaluate(ev, lo, hi, floor)
        ex.log(f"  {tier}/{split}/{target}/{model}: "
               f"n={len(ev)} cov={overall['coverage']:.3f} "
               f"circuit_cov={overall['circuit_coverage']:.3f} "
               f"q={q:.3f}")

        dim_groups = []
        for dim in GROUP_DIMS:
            for value, sub in ev.groupby(dim, sort=True):
                mask = ev.index.isin(sub.index)
                rec = {"feature_tier": tier, "split": split, "target": target,
                       "model": model, "dimension": dim,
                       "group_value": str(value),
                       "n_circuits": int(sub.circuit_id.nunique()),
                       "n_rows": int(len(sub))}
                rec.update(group_metrics(sub, lo[mask], hi[mask], floor))
                dim_groups.append(rec)

                coverage_rows.append({
                    **{k: rec[k] for k in
                       ["feature_tier", "split", "target", "model", "dimension",
                        "group_value", "n_circuits", "n_rows"]},
                    "coverage": rec["coverage"],
                    "circuit_coverage": rec["circuit_coverage"]})
                under_rows.append({
                    **{k: rec[k] for k in
                       ["feature_tier", "split", "target", "model", "dimension",
                        "group_value", "n_circuits", "n_rows"]},
                    "point_u10": rec["point_u10"],
                    "upper_bound_u10": rec["upper_bound_u10"],
                    "median_upper_to_true": rec["median_upper_to_true"],
                    "p90_upper_to_true": rec["p90_upper_to_true"],
                    "point_mdale_clipped": rec["point_mdale_clipped"]})
                width_rows.append({
                    **{k: rec[k] for k in
                       ["feature_tier", "split", "target", "model", "dimension",
                        "group_value", "n_circuits", "n_rows"]},
                    "median_interval_width_dex":
                        rec["median_interval_width_dex"],
                    "p90_interval_width_dex": rec["p90_interval_width_dex"],
                    "upper_bound_mdale_clipped":
                        rec["upper_bound_mdale_clipped"]})

        def pick(rows, key, reverse):
            if not rows:
                return None
            return sorted(rows, key=lambda r: r[key], reverse=reverse)[0]

        low_cov = pick(dim_groups, "coverage", False)
        high_u10 = pick(dim_groups, "upper_bound_u10", True)
        high_point_u10 = pick(dim_groups, "point_u10", True)
        wide = pick(dim_groups, "median_interval_width_dex", True)
        worst_rows.append({
            "feature_tier": tier, "split": split, "target": target,
            "model": model, "conformal_q_log1p": q,
            "overall_coverage": overall["coverage"],
            "overall_circuit_coverage": overall["circuit_coverage"],
            "worst_coverage_dim": low_cov["dimension"],
            "worst_coverage_value": low_cov["group_value"],
            "worst_coverage": low_cov["coverage"],
            "worst_circuit_coverage": low_cov["circuit_coverage"],
            "worst_upper_u10_dim": high_u10["dimension"],
            "worst_upper_u10_value": high_u10["group_value"],
            "worst_upper_u10": high_u10["upper_bound_u10"],
            "worst_point_u10_dim": high_point_u10["dimension"],
            "worst_point_u10_value": high_point_u10["group_value"],
            "worst_point_u10": high_point_u10["point_u10"],
            "widest_dim": wide["dimension"],
            "widest_value": wide["group_value"],
            "widest_median_width_dex": wide["median_interval_width_dex"]})

    cov_df = pd.DataFrame(coverage_rows)
    under_df = pd.DataFrame(under_rows)
    width_df = pd.DataFrame(width_rows)
    worst_df = pd.DataFrame(worst_rows)
    ex.table(cov_df, "group_coverage.csv")
    ex.table(under_df, "group_underestimation.csv")
    ex.table(width_df, "group_interval_width.csv")
    ex.table(worst_df, "worst_case_analysis.csv")

    ex.save_metrics(
        alpha=ALPHA, calibration_fraction=CAL_FRACTION, seed=SEED,
        calibration_unit="circuit_id", group_dimensions=GROUP_DIMS,
        models=sorted(d.model.unique()), targets=sorted(d.target.unique()),
        n_subgroups=int(len(cov_df)),
        worst_case=worst_df.to_dict("records"),
        caveat=("Per-group reliability replay of the frozen EXP-05 supplement "
                "predictions under the EXP-08 circuit-grouped conformal "
                "protocol. Groups are sliced by physical error rate, logical "
                "error budget and factory configuration. Coverage and "
                "underestimation are reported per subgroup, with the "
                "lowest-coverage, highest-U10 and widest subgroup flagged per "
                "model/target/tier/split. Calibration/evaluation circuits are "
                "disjoint by circuit_id but both come from EXP-05's original "
                "test split; this is not a fresh holdout, so coverage may be "
                "mildly optimistic. Intervals are in log1p space; the "
                "conservative upper bound is expm1(log1p(pred)+q)."))
    ex.finalize()
    print("\n=== EXP-13 WORST-CASE GROUP RELIABILITY ===")
    print(worst_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
