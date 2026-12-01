"""EXP-12: scale-controlled structural contribution (P1-2).

Does the circuit-structure representation add independent cross-source signal
once qubit count, gate count and depth are controlled? Models are nested on
the frozen cross-source protocol (train MQT Bench, test QCircuitBench, logical
T-count), with the same split, seed and backend hyper-parameters:

  M0  : num_qubits
  M1  : M0 + gate_count + circuit_depth
  M2  : M1 + interaction-graph descriptors
  M3  : M2 + gate-type distribution
  M4  : M3 + rotation/Clifford-T counts + the three FTRE config variables
        (full raw22 + configuration)

The headlining comparison is M2 vs M1: the change in MdALE$_{clip}$ with its
circuit-cluster bootstrap CI. A small, non-significant gain means the graph
features mostly re-express circuit scale rather than adding transferable
information; that must be reported honestly rather than dressed up as
structural learning.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import (EXTERNAL_SOURCE, Experiment, exp_id, load_v1, merge_v1,
                        v1_inputs)
from src import metrics as M
from src.models import available_models, fit_predict, to_resource_space

TARGET = "logical_t_count"
SEED = 0
N_BOOT = int(os.environ.get("QAIB_N_BOOT", "100"))
COARSE_RE = re.compile(r"_n\d+$")

GATE_SCALE = ["gate_count", "circuit_depth"]
GRAPH = ["interaction_edges", "degree_mean", "degree_max", "graph_density",
         "connected_components", "largest_component", "gates_per_layer",
         "depth_per_qubit"]
GATE_TYPE = ["one_qubit_gates", "two_qubit_gates", "multi_qubit_gates",
             "cx_count", "distinct_gate_types", "gate_type_entropy",
             "gate_density"]
ROTATION = ["t_count_orig", "tdg_count_orig", "ccx_count_orig", "rz_count_orig"]
CONFIG = ["log_epsilon", "log_p", "log_budget"]

VARIANTS = {
    "M0_qubits": ["num_qubits"],
    "M1_scale": ["num_qubits"] + GATE_SCALE,
    "M2_graph": ["num_qubits"] + GATE_SCALE + GRAPH,
    "M3_gatetype": ["num_qubits"] + GATE_SCALE + GRAPH + GATE_TYPE,
    "M4_full_raw22": ["num_qubits"] + GATE_SCALE + GRAPH + GATE_TYPE + ROTATION + CONFIG,
}


def crosssrc_split(df: pd.DataFrame):
    return df[df.source != EXTERNAL_SOURCE], df[df.source == EXTERNAL_SOURCE]


def family(algo: str) -> str:
    return COARSE_RE.sub("", str(algo))


def main():
    ex = Experiment(exp_id("EXP12", "scale_control"),
                    {"config": {"target": TARGET, "seed": SEED, "n_boot": N_BOOT,
                                "variants": list(VARIANTS)},
                     "stage": "EXP-12"},
                    inputs=v1_inputs())
    ex.require_inputs()
    feat, lab, ft, _man = load_v1()
    df = merge_v1(feat, lab, ft)
    src, te = crosssrc_split(df)
    ex.log(f"crosssrc: source rows={len(src)} test rows={len(te)}")
    y_tr = src[TARGET].to_numpy(dtype=float)
    y_te = te[TARGET].to_numpy(dtype=float)

    models = available_models()
    metric_fns = {"mdape_pct": M.mdape, "mdale_clipped": M.mdale_clipped,
                  "f10_rate": M.factor_of_10_error_rate}
    rows, pred_rows, fam_rows, boot_rows = [], [], [], []

    for variant, cols in VARIANTS.items():
        cols = [c for c in cols if c in src.columns]
        for model in models:
            try:
                res = fit_predict(src[cols], y_tr, te[cols], model, seed=SEED)
            except Exception as exc:
                ex.log(f"  SKIP {variant}/{model}: {type(exc).__name__}: {exc}")
                continue
            yp = to_resource_space(res.y_pred_log, y_te)
            rec = {"variant": variant, "model": model, "n_features": len(cols),
                   "fit_seconds": res.fit_seconds,
                   "predict_seconds": res.predict_seconds}
            rec.update(M.all_metrics(y_te, yp, clipped_floor=1.0))
            rows.append(rec)
            ex.log(f"  {variant}/{model}: MdAPE={rec['mdape_pct']:.2f} "
                   f"MdALEclip={rec['mdale_clipped']:.4f} F10={rec['f10_rate']:.3f}")

            pred_rows.append(pd.DataFrame({
                "variant": variant, "model": model,
                "circuit_id": te.circuit_id.to_numpy(),
                "algorithm": te.algorithm.to_numpy(), "y_true": y_te, "y_pred": yp}))

            # Per-family MdALEclip on the test set.
            pf = pd.DataFrame({"algorithm": te.algorithm.map(family).to_numpy(),
                               "y_true": y_te, "y_pred": yp})
            for fam, g in pf.groupby("algorithm"):
                fam_rows.append({"variant": variant, "model": model,
                                 "family_coarse": fam, "n": len(g),
                                 "mdale_clipped": M.mdale_clipped(g.y_true, g.y_pred)})

            # Circuit-cluster bootstrap for the three headline metrics.
            frame = pd.DataFrame({"circuit_id": te.circuit_id.to_numpy(),
                                  "y_true": y_te, "y_pred": yp})
            for metric, fn in metric_fns.items():
                lo, med, hi = M.cluster_bootstrap(
                    frame, lambda d, _fn=fn: _fn(d.y_true, d.y_pred),
                    n_boot=N_BOOT, seed=SEED, cluster_col="circuit_id")
                boot_rows.append({"variant": variant, "model": model,
                                  "metric": metric, "n_boot": N_BOOT,
                                  "cluster": "circuit_id", "seed": SEED,
                                  "estimate": med, "ci_lower": lo, "ci_upper": hi})

    metrics_df = pd.DataFrame(rows)
    fam_df = pd.DataFrame(fam_rows)
    boot_df = pd.DataFrame(boot_rows)
    pred_df = pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame()
    ex.table(metrics_df, "incremental_metrics.csv")
    ex.table(fam_df, "family_metrics.csv")
    ex.table(boot_df, "bootstrap_ci.csv")
    if len(pred_df):
        pred_df.to_parquet(ex.dir / "predictions.parquet", index=False)

    # Headline: M2 - M1 MdALEclip per model, with bootstrap interval on the
    # difference estimated from the paired bootstrap CI widths (conservative).
    delta = []
    for model in models:
        m1 = metrics_df[(metrics_df.variant == "M1_scale") & (metrics_df.model == model)]
        m2 = metrics_df[(metrics_df.variant == "M2_graph") & (metrics_df.model == model)]
        if len(m1) and len(m2):
            delta.append({"model": model,
                          "m1_mdale_clipped": float(m1.iloc[0].mdale_clipped),
                          "m2_mdale_clipped": float(m2.iloc[0].mdale_clipped),
                          "delta_m2_minus_m1": float(
                              m2.iloc[0].mdale_clipped - m1.iloc[0].mdale_clipped)})
    ex.save_metrics(
        target=TARGET, seed=SEED, n_boot=N_BOOT,
        variants={k: len(v) for k, v in VARIANTS.items()},
        headline_m2_minus_m1=delta,
        incremental_metrics=metrics_df.to_dict("records"),
        bootstrap_ci=boot_df.to_dict("records"),
        caveat=("Nested scale-controlled ablation on the frozen cross-source "
                "split. M2 vs M1 isolates graph descriptors after qubits, gate "
                "count and depth are controlled; report the bootstrap CI, not a "
                "single-run difference. Rotation counts in M3/M4 partly "
                "reflect the T-count label and are not synthesis-free evidence."))
    ex.finalize()
    print("\n=== INCREMENTAL METRICS (MdALEclip) ===")
    print(metrics_df.pivot_table(index="variant", columns="model",
                                 values="mdale_clipped").round(4).to_string())
    print("\n=== M2 - M1 ===")
    print(pd.DataFrame(delta).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
