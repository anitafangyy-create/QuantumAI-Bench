"""EXP-11: close the three remaining sensitivity/coverage gaps.

Three self-contained studies, all read frozen artifacts except the grid
refits in Part B, which reuse the EXP-05 frozen labels and split convention:

  A. Epsilon-stratified error: runtime/physical error stratified by the
     synthesis precision ``synthesis_epsilon`` bin, on frozen EXP-05 HGB
     predictions. Answers whether runtime prediction error concentrates at
     rotation-heavy (positive-epsilon) circuits.

  B. Grid conformal for ridge/rf: refit ridge and random forest on the frozen
     EXP-05 sensitivity labels with the EXP-05 split convention, then attach
     split-conformal intervals the same way as EXP-08. Closes the EXP-08
     HGB-only coverage gap on the physical grid.

  C. Cross-source calibrated conformal: group-conformal intervals on frozen
     EXP-01 cross-source predictions (trained on MQT Bench, evaluated on the
     independently generated QCircuitBench corpus). Point prediction is
     cross-source (target circuits unseen at training), but the interval is
     calibrated on a disjoint subset of target-domain labels; this is NOT a
     zero-shot coverage guarantee. It covers ridge/rf/xgb/mlp on logical
     T-count and physical qubits.

Conformal intervals are group-conformal at circuit level, in log1p space,
alpha=0.10; calibration and evaluation circuits are disjoint by
``circuit_id``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import Experiment, V2RES, exp_id, get_feature_columns, load_v1
from src import metrics as M
from src import conformal as C
from src.models import fit_predict, to_resource_space

EXP05_DIR = "EXP05_sensitivity_v2_20261110"
EXP01_DIR = "EXP01_metric_audit_v2_20261110"
ALPHA = 0.10
CAL_FRACTION = 0.5
SEED = 42
CLIP_FLOOR = {"physical_qubits": 1.0, "runtime_seconds": 1e-9,
              "logical_t_count": 1.0}
GRID_MODELS = ["ridge", "rf"]
CROSS_MODELS = ["ridge", "rf", "hgb", "xgb", "mlp_gpu"]
MAX_TRAIN_ROWS = 400_000  # same circuit-level subsample cap as EXP-05


# --------------------------------------------------------------------------- #
# group-conformal core (shared with EXP-08; one score per circuit)
# --------------------------------------------------------------------------- #
def run_conformal(g: pd.DataFrame, target: str, floor: float,
                  worst_col: str | None = None) -> dict:
    cal, ev = C.circuit_split(g, CAL_FRACTION, SEED)
    group_scores = C.group_nonconformity(cal)
    q = C.conformal_quantile(group_scores.to_numpy(dtype=float), ALPHA)
    h = ev.y_pred.to_numpy(dtype=float)
    lo, hi = C.conformal_interval(h, q)
    rec = C.evaluate(ev, lo, hi, floor, worst_col=worst_col)
    rec.update({
        "n_cal_circuits": len(cal[C.GROUP_COL].unique()),
        "n_cal_rows": len(cal),
        "conformal_q_log1p": q,
        "calibration_unit": "circuit_id (max residual over configurations)",
    })
    return rec


# --------------------------------------------------------------------------- #
# Part A: label-side epsilon sensitivity. The frozen EXP-05 HGB prediction file
# does not carry the synthesis_epsilon tag, so per-epsilon prediction error is
# reported only for the Part B refit models; here we measure how the analytic
# labels themselves move across the three precision variants.
# --------------------------------------------------------------------------- #
def epsilon_label_sensitivity(ex: Experiment) -> tuple[pd.DataFrame, pd.DataFrame]:
    lab = pd.read_parquet(ex.dir.parent / EXP05_DIR / "sensitivity_labels.parquet")
    lab = lab[lab.status == "feasible"]
    per_eps = lab.groupby("synthesis_epsilon").agg(
        n_rows=("circuit_id", "size"),
        n_circuits=("circuit_id", "nunique"),
        median_runtime_seconds=("runtime_seconds", "median"),
        median_physical_qubits=("physical_qubits", "median"),
        median_code_distance=("code_distance", "median"),
    ).reset_index().sort_values("synthesis_epsilon")
    per_eps["epsilon_bin"] = per_eps.synthesis_epsilon.map(lambda v: f"eps={v:g}")
    ex.table(per_eps, "epsilon_label_sensitivity.csv")

    keys = ["circuit_id", "physical_error_rate", "logical_error_budget", "factory_id"]
    variants = sorted(lab.synthesis_epsilon.unique())
    ratios = []
    if len(variants) == 3:
        lo, mid, hi = variants
        pr = lab.pivot_table(index=keys, columns="synthesis_epsilon",
                             values="runtime_seconds").dropna()
        pp = lab.pivot_table(index=keys, columns="synthesis_epsilon",
                             values="physical_qubits").dropna()
        r_rt = (pr[hi] / pr[lo]).replace([np.inf, -np.inf], np.nan).dropna()
        r_pq = (pp[hi] / pp[lo]).replace([np.inf, -np.inf], np.nan).dropna()
        ratios = [{
            "contrast": f"runtime eps={hi:g} / eps={lo:g}",
            "n_groups": int(len(r_rt)),
            "median_ratio": float(r_rt.median()),
            "q25_ratio": float(r_rt.quantile(0.25)),
            "q75_ratio": float(r_rt.quantile(0.75)),
            "fraction_ratio_lt_0.9": float((r_rt < 0.9).mean()),
        }, {
            "contrast": f"physical_qubits eps={hi:g} / eps={lo:g}",
            "n_groups": int(len(r_pq)),
            "median_ratio": float(r_pq.median()),
            "q25_ratio": float(r_pq.quantile(0.25)),
            "q75_ratio": float(r_pq.quantile(0.75)),
            "fraction_ratio_lt_0.9": float((r_pq < 0.9).mean()),
        }]
    ratio_df = pd.DataFrame(ratios)
    ex.table(ratio_df, "epsilon_label_ratios.csv")
    ex.log(f"Part A: {len(per_eps)} epsilon variants, {len(ratios)} contrasts")
    return per_eps, ratio_df


# --------------------------------------------------------------------------- #
# Part B: ridge/rf grid refit + conformal on frozen EXP-05 labels
# --------------------------------------------------------------------------- #
def grid_refit_conformal(ex: Experiment) -> pd.DataFrame:
    feat, lab_v1, _ft, _man = load_v1()
    lab = pd.read_parquet(ex.dir.parent / EXP05_DIR / "sensitivity_labels.parquet")
    lab = lab[lab.status == "feasible"].copy()
    lab["log_p"] = np.log10(lab.physical_error_rate)
    lab["log_budget"] = np.log10(lab.logical_error_budget)
    lab["log_epsilon"] = np.log10(lab.synthesis_epsilon.clip(lower=1e-12))

    rows, preds = [], []
    for tier_name in ("raw22", "full28"):
        cols = get_feature_columns(tier_name, feat)
        ok = lab.merge(feat[["circuit_id"] + cols].drop_duplicates("circuit_id"),
                       on="circuit_id", how="inner")
        if len(ok) > MAX_TRAIN_ROWS:
            rng = np.random.default_rng(42)
            ids = ok.circuit_id.unique()
            keep = set(rng.choice(ids, size=max(1, int(len(ids) * MAX_TRAIN_ROWS / len(ok))),
                                  replace=False))
            ok = ok[ok.circuit_id.isin(keep)].copy()
        Xcols = cols + ["log_epsilon", "log_p", "log_budget", "factory_patches"]

        gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
        tr_i, te_i = next(gss.split(ok, groups=ok.circuit_id))
        hold = (ok.physical_error_rate == 2e-3) | (ok.logical_error_budget == 1e-2)
        splits = {"grouped_by_circuit": (ok.iloc[tr_i], ok.iloc[te_i]),
                  "heldout_config_extremes": (ok[~hold], ok[hold])}

        for split_name, (tr, te) in splits.items():
            for target in ["physical_qubits", "runtime_seconds"]:
                for model in GRID_MODELS:
                    try:
                        r = fit_predict(tr[Xcols], tr[target].to_numpy(dtype=float),
                                        te[Xcols], model, seed=0)
                    except Exception as exc:  # mirror EXP-05 skip policy
                        ex.log(f"  SKIP {tier_name}/{split_name}/{target}/{model}: {exc}")
                        continue
                    yp = to_resource_space(r.y_pred_log, te[target].to_numpy(dtype=float))
                    frame = pd.DataFrame({
                        "feature_tier": tier_name, "split": split_name,
                        "target": target, "model": model,
                        "circuit_id": te.circuit_id.to_numpy(),
                        "synthesis_epsilon": te.synthesis_epsilon.to_numpy(),
                        "y_true": te[target].to_numpy(dtype=float), "y_pred": yp})
                    preds.append(frame)
                    rec = {"feature_tier": tier_name, "split": split_name,
                           "target": target, "model": model, "holdout": "grid_refit"}
                    rec.update(run_conformal(frame, target, CLIP_FLOOR[target]))
                    rows.append(rec)
                    ex.log(f"  B {tier_name}/{split_name}/{target}/{model}: "
                           f"coverage={rec['coverage']:.3f} width="
                           f"{rec['median_interval_width_dex']:.3f} dex")
    out = pd.DataFrame(rows)
    ex.table(out, "conformal_grid_ridge_rf.csv")
    err_rows = []
    if preds:
        allp = pd.concat(preds, ignore_index=True)
        ex.table(allp, "grid_refit_predictions.csv")
        for (tier, split, target, model, eps), g in allp.groupby(
                ["feature_tier", "split", "target", "model", "synthesis_epsilon"]):
            y = g.y_true.to_numpy(dtype=float)
            h = g.y_pred.to_numpy(dtype=float)
            floor = CLIP_FLOOR[target]
            err_rows.append({
                "feature_tier": tier, "split": split, "target": target,
                "model": model, "epsilon_value": float(eps),
                "n_rows": int(len(g)), "n_circuits": int(g.circuit_id.nunique()),
                "mdale_clipped": M.mdale_clipped(y, h, floor=floor),
                "u10_rate": M.underestimation_rate(y, h),
                "f10_rate": M.factor_of_10_error_rate(y, h),
            })
        err_df = pd.DataFrame(err_rows).sort_values(
            ["target", "model", "epsilon_value"])
        ex.table(err_df, "epsilon_model_error.csv")
    return out


# --------------------------------------------------------------------------- #
# Part C: cross-source calibrated group-conformal on frozen EXP-01 predictions
# --------------------------------------------------------------------------- #
def crosssrc_conformal(ex: Experiment) -> pd.DataFrame:
    d = pd.read_parquet(ex.dir.parent / EXP01_DIR / "predictions_all.parquet")
    d = d[d.protocol == "crosssrc"]
    rows = []
    for (target, model), g in d.groupby(["target", "model"]):
        if model not in CROSS_MODELS:
            continue
        floor = CLIP_FLOOR[target]
        rec = {"target": target, "model": model,
               "holdout": "crosssrc_calibrated_disjoint_target_circuits",
               "feature_tier": "full28"}
        rec.update(run_conformal(g, target, floor, worst_col="algorithm"))
        rows.append(rec)
        ex.log(f"  C {target}/{model}: row cov={rec['coverage']:.3f} "
               f"circuit cov={rec['circuit_coverage']:.3f} "
               f"width={rec['median_interval_width_dex']:.3f} dex "
               f"upper U10={rec['upper_bound_u10']:.4f}")
    out = pd.DataFrame(rows).sort_values(["target", "model"])
    ex.table(out, "conformal_crosssrc.csv")
    return out


def main():
    inputs = [V2RES / EXP05_DIR / "sensitivity_labels.parquet",
              V2RES / EXP01_DIR / "predictions_all.parquet"]
    ex = Experiment(exp_id("EXP11", "gap_closure"),
                    {"config": {"alpha": ALPHA, "calibration_fraction": CAL_FRACTION,
                                "seed": SEED, "grid_models": GRID_MODELS,
                                "cross_models": CROSS_MODELS,
                                "calibration_unit": "circuit_id"},
                     "stage": "EXP-11"},
                    inputs=inputs)
    per_eps, ratio_df = epsilon_label_sensitivity(ex)
    grid = grid_refit_conformal(ex)
    cross = crosssrc_conformal(ex)

    ex.save_metrics(
        alpha=ALPHA, calibration_fraction=CAL_FRACTION, seed=SEED,
        epsilon_variants=int(len(per_eps)),
        epsilon_label_contrasts=int(len(ratio_df)),
        grid_conformal_groups=int(len(grid)),
        crosssrc_conformal_groups=int(len(cross)),
        epsilon_label_summary=per_eps.to_dict("records"),
        epsilon_label_ratios=ratio_df.to_dict("records"),
        caveat=("Part A reports label-side epsilon sensitivity; frozen EXP-05 HGB "
                "predictions do not carry the epsilon tag, so per-epsilon prediction "
                "error is available only for the Part B ridge/rf refits. Part B "
                "refits ridge/rf on frozen EXP-05 labels with the EXP-05 split "
                "convention and is not a fresh model holdout. Part C uses frozen "
                "EXP-01 cross-source predictions: the point prediction is "
                "cross-source (trained on MQT Bench, QCircuitBench circuits unseen "
                "at training), but the conformal interval is calibrated on a "
                "disjoint subset of target-domain circuits, so this is "
                "cross-source calibrated conformal evaluation, NOT zero-shot "
                "coverage. Calibration is group-conformal at circuit level. "
                "Intervals are in log1p space; runtime_seconds stays HGB-only on "
                "the grid because its label is an analytic formula."))
    ex.finalize()
    print("\n=== EPSILON LABEL SENSITIVITY ===")
    print(per_eps.round(4).to_string(index=False))
    print(ratio_df.round(4).to_string(index=False))
    print("\n=== GRID CONFORMAL (ridge/rf) ===")
    print(grid.round(4).to_string(index=False))
    print("\n=== CROSSSRC CALIBRATED CONFORMAL (disjoint target circuits) ===")
    print(cross.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
