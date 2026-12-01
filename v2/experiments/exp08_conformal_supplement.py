"""EXP-08 supplement: group-conformal intervals for the GPU back-ends.

The frozen EXP-08 run attaches group-conformal intervals to the frozen EXP-05
HGB predictions only. This supplement replays the identical conformal
protocol (circuit-level maximum residual, split by disjoint ``circuit_id``)
over the frozen HGB predictions plus the EXP-05 GPU supplement back-ends
(ridge, RF, XGBoost, CUDA MLP) refit on the same frozen partition.

Conformal calibration/evaluation circuits are disjoint by ``circuit_id``;
both subsets come from EXP-05's original test split, so the model never
trained on either, but this is not a fresh holdout (see ``conformal.py``).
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
PREDS = EXP05_DIR / "sensitivity_predictions.csv"
SUPPLEMENT_GLOB = "EXP05_sensitivity_gpu_v2_*"
ALPHA = 0.10
CAL_FRACTION = 0.5
SEED = 42
CLIP_FLOOR = {"physical_qubits": 1.0, "runtime_seconds": 1e-9}


def latest_supplement_dir() -> Path | None:
    cands = sorted(V2RES.glob(SUPPLEMENT_GLOB))
    for d in reversed(cands):
        if ((d / "supplement_predictions.parquet").exists()
                or (d / "supplement_predictions.csv").exists()):
            return d
    return None


def _read_preds(p: Path) -> pd.DataFrame:
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def run_group(g: pd.DataFrame, target: str) -> dict:
    cal, ev = C.circuit_split(g, CAL_FRACTION, SEED)
    group_scores = C.group_nonconformity(cal)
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
    supp_dir = latest_supplement_dir()
    supp = None
    if supp_dir is not None:
        supp = (supp_dir / "supplement_predictions.parquet"
                if (supp_dir / "supplement_predictions.parquet").exists()
                else supp_dir / "supplement_predictions.csv")
    inputs = [PREDS] + ([supp] if supp else [])
    ex = Experiment(
        exp_id("EXP08", "conformal_gpu"),
        {"config": {"alpha": ALPHA, "calibration_fraction": CAL_FRACTION,
                    "seed": SEED, "calibration_unit": "circuit_id",
                    "source": str(PREDS.relative_to(
                        Path(__file__).resolve().parents[2])),
                    "supplement": (str(supp.relative_to(
                        Path(__file__).resolve().parents[2])) if supp else None)},
         "stage": "EXP-08 supplement"},
        inputs=inputs,
    )
    ex.require_inputs()

    frames = [pd.read_csv(PREDS)]
    supp_models: set[str] = set()
    if supp is not None:
        sdf = _read_preds(supp)
        supp_models = set(sdf.model.unique())
        # Prefer supplement rows for the back-ends it covers; frozen HGB is
        # not double-counted.
        frames[0] = frames[0][~frames[0].model.isin(supp_models)]
        frames.append(sdf)
        ex.log(f"loaded GPU supplement backends {sorted(supp_models)} from {supp.name}")

    d = pd.concat(frames, ignore_index=True)
    d = d[np.isfinite(d.y_true) & np.isfinite(d.y_pred)]
    ex.log(f"loaded {len(d)} finite predictions from EXP-05 "
           f"(models: {sorted(d.model.unique())})")

    rows = []
    for (tier, split, target, model), g in d.groupby(
            ["feature_tier", "split", "target", "model"], sort=True):
        rec = {"feature_tier": tier, "split": split, "target": target,
               "model": model}
        rec.update(run_group(g, target))
        rows.append(rec)
        ex.log(f"  {tier}/{split}/{target}/{model}: row cov={rec['coverage']:.3f} "
               f"circuit cov={rec['circuit_coverage']:.3f} "
               f"worst={rec['worst_group_coverage']:.3f} "
               f"width={rec['median_interval_width_dex']:.3f} dex "
               f"point U10={rec['point_u10']:.3f} "
               f"upper U10={rec['upper_bound_u10']:.3f}")

    out = pd.DataFrame(rows)
    ex.table(out, "conformal_intervals.csv")
    ex.save_metrics(
        alpha=ALPHA, calibration_fraction=CAL_FRACTION, seed=SEED,
        calibration_unit="circuit_id",
        models=sorted(d.model.unique()),
        n_groups=len(out),
        results=out.to_dict("records"),
        caveat=("Supplement replay of the frozen EXP-08 group-conformal "
                "protocol over frozen HGB predictions plus the EXP-05 GPU "
                "supplement back-ends refit on the identical frozen partition; "
                "if the supplement is absent the replay falls back to frozen "
                "HGB alone. Circuit-level simultaneous coverage and "
                "worst-factory coverage are reported alongside row coverage. "
                "Calibration/evaluation circuits are disjoint by circuit_id "
                "but both come from EXP-05's original test split; the model "
                "never trained on them, yet this is not a fresh holdout, so "
                "coverage may be mildly optimistic. Intervals are in log1p "
                "space; the conservative upper bound is "
                "expm1(log1p(pred)+q)."))
    ex.finalize()
    print("\n=== EXP-08 SUPPLEMENT GROUP-CONFORMAL RESULTS ===")
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
