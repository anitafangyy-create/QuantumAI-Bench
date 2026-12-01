"""EXP-15: three-source cross-transfer matrix.

The paper's cross-source claim rests on one pair, MQT Bench -> QCircuitBench.
This experiment adds the two missing rows that the reviewer asked for, using
QASMBench as an independent third corpus, and reports the full 3x3 matrix
(all off-diagonal cells) under one protocol:

  * features: raw22 (synthesis-free) and full28 (post-decomposition);
  * target: logical_t_count;
  * models: whatever ``available_models()`` exposes on this host;
  * metric: the same ``all_metrics`` used everywhere else, so MdAPE,
    MdALE_clip and F10 are comparable across cells.

Third-source rows come from ``v2/scripts/build_third_source.py``, which writes
only into ``processed_data/third_source_qasmbench/``. The frozen V1 tables that
every other experiment reads are never modified, so EXP-01..EXP-14 stay
reproducible; this experiment merely *reads* them.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import metrics as M
from src.common import (PROC, Experiment, exp_id, get_feature_columns,
                        load_v1, merge_v1, v1_inputs)
from src.models import fit_predict, to_resource_space

TARGET = "logical_t_count"
THIRD_DIR = PROC / "third_source_qasmbench"
PAIRS = [
    ("MQT->QCB", "MQT_Bench", "qcircuitbench"),
    ("MQT->QASMBench", "MQT_Bench", "QASMBench"),
    ("QCB->QASMBench", "qcircuitbench", "QASMBench"),
    ("QASMBench->MQT", "QASMBench", "MQT_Bench"),
    ("QASMBench->QCB", "QASMBench", "qcircuitbench"),
]
TIERS = ["raw22", "full28"]


def load_third() -> pd.DataFrame:
    """Assemble merged third-source frame with the frozen column conventions."""
    f3 = pd.read_parquet(THIRD_DIR / "circuit_features.parquet")
    l3 = pd.read_parquet(THIRD_DIR / "logical_resources.parquet")
    r3 = pd.read_parquet(THIRD_DIR / "fault_tolerant_resources.parquet")
    keep = ["circuit_id", "num_qubits", "gate_count", "circuit_depth",
            "one_qubit_gates", "two_qubit_gates", "multi_qubit_gates",
            "cx_count", "t_count_orig", "tdg_count_orig", "ccx_count_orig",
            "rz_count_orig", "distinct_gate_types", "gate_type_entropy",
            "gate_density", "gates_per_layer", "depth_per_qubit",
            "interaction_edges", "degree_mean", "degree_max", "graph_density",
            "connected_components", "largest_component", "n_clifford_rz",
            "n_nonclifford_rz", "t_count_clifford_part", "t_depth_structural",
            "clifford_ops_after_ct", "cx_after_ct"]
    df = r3.merge(l3[["circuit_id", "synthesis_epsilon", "logical_t_count",
                      "logical_t_depth", "logical_qubits"]],
                  on=["circuit_id", "synthesis_epsilon"], how="inner")
    fcols = ["circuit_id"] + [c for c in keep
                              if c in f3.columns and c not in r3.columns]
    df = df.merge(f3[fcols].drop_duplicates("circuit_id"),
                  on="circuit_id", how="left")
    df["log_epsilon"] = np.log10(df["synthesis_epsilon"])
    df["log_p"] = np.log10(df["physical_error_rate"])
    df["log_budget"] = np.log10(df["logical_error_budget"])
    df = df[df["status"] == "feasible"].copy()
    for t in ("logical_t_count", "logical_t_depth", "logical_qubits",
              "physical_qubits", "runtime_seconds"):
        df[t] = pd.to_numeric(df[t], errors="coerce")
    return df.dropna(subset=["logical_t_count", "logical_t_depth",
                             "logical_qubits", "physical_qubits",
                             "runtime_seconds"])


def main() -> None:
    ex = Experiment(
        exp_id("EXP15", "third_source"),
        {"config": {"target": TARGET, "tiers": TIERS,
                    "pairs": [list(p) for p in PAIRS],
                    "third_source": "QASMBench (static, <=60 qubits)"},
         "stage": "EXP-15 three-source cross-transfer matrix"},
        inputs=v1_inputs() + [THIRD_DIR / "circuit_features.parquet",
                              THIRD_DIR / "logical_resources.parquet",
                              THIRD_DIR / "fault_tolerant_resources.parquet"])
    ex.require_inputs()

    feat, lab, ft, _ = load_v1()
    frozen = merge_v1(feat, lab, ft)
    third = load_third()
    df = pd.concat([frozen, third], ignore_index=True)

    counts = df.groupby("source").circuit_id.nunique().to_dict()
    ex.log(f"sources: {counts}; third-source families="
           f"{third.algorithm.nunique()}")

    rows = []
    preds = []
    for tier in TIERS:
        cols = get_feature_columns(tier, df)
        for name, src_tr, src_te in PAIRS:
            tr = df[df.source == src_tr]
            te = df[df.source == src_te]
            if not len(tr) or not len(te):
                ex.log(f"  SKIP {name}/{tier}: empty split")
                continue
            for model in ex_cfg_models():
                try:
                    r = fit_predict(tr[cols], tr[TARGET].to_numpy(dtype=float),
                                    te[cols], model, seed=0)
                except Exception as exc:  # noqa: BLE001 - unavailable back-end
                    ex.log(f"  SKIP {name}/{tier}/{model}: {type(exc).__name__}: {exc}")
                    continue
                pred = to_resource_space(r.y_pred_log, te[TARGET].to_numpy(dtype=float))
                met = M.all_metrics(te[TARGET].to_numpy(dtype=float), pred)
                rows.append({
                    "pair": name, "train_source": src_tr, "test_source": src_te,
                    "feature_tier": tier, "model": model,
                    "n_train": int(len(tr)), "n_test": int(len(te)),
                    "n_test_circuits": int(te.circuit_id.nunique()),
                    **{k: float(v) for k, v in met.items()},
                    "fit_seconds": round(float(r.fit_seconds), 4),
                    "predict_seconds": round(float(r.predict_seconds), 4),
                    "device": r.device,
                })
                preds.append(pd.DataFrame({
                    "pair": name, "feature_tier": tier, "model": model,
                    "circuit_id": te.circuit_id.to_numpy(),
                     "algorithm": te.algorithm.to_numpy(),
                    "source": te.source.to_numpy(),
                    "y_true": te[TARGET].to_numpy(dtype=float),
                    "y_pred": pred}))

    mat = pd.DataFrame(rows)
    ex.table(mat, "cross_source_matrix.csv")
    if preds:
        ex.table(pd.concat(preds, ignore_index=True).head(200000),
                 "cross_source_predictions_head.csv")

    # Cell-level summary: every model, median over models, for both tiers.
    summ = (mat.groupby(["pair", "feature_tier"])[
        ["mdape_pct", "mdale_clipped", "f10_rate", "u10_rate"]]
        .agg(["median", "min", "max"]).round(4))
    summ.columns = ["_".join(c) for c in summ.columns]
    summ = summ.reset_index()
    ex.table(summ, "matrix_summary.csv")

    ex.save_metrics(
        target=TARGET, tiers=TIERS,
        third_source={
            "name": "QASMBench",
            "n_circuits": int(third.circuit_id.nunique()),
            "n_families": int(third.algorithm.nunique()),
            "n_rows": int(len(third)),
            "frozen_tables_untouched": True,
        },
        sources_by_rows={k: int(v) for k, v in counts.items()},
        matrix=mat.to_dict("records"),
        summary=summ.to_dict("records"),
        caveat=("QASMBench contributes 73 static circuits (<=60 qubits, no "
                "classical feed-forward) over 50 coarse families, built by "
                "v2/scripts/build_third_source.py into "
                "processed_data/third_source_qasmbench; the frozen V1 tables "
                "are untouched. Third-source families overlap the MQT Bench "
                "families, so these cells test source shift, not family shift; "
                "model count is restricted to the back-ends available on this "
                "host, so cross-host comparisons should read the matrix column, "
                "not the headline table."))
    ex.finalize()
    print(mat.groupby(["pair", "feature_tier"])["mdale_clipped"]
          .median().round(3).to_string())


def ex_cfg_models() -> list[str]:
    from src.models import available_models
    return available_models()


if __name__ == "__main__":
    main()
