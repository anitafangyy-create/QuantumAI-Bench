"""Fast function-level smoke test for EXP-01..05 (small samples, no full runs)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.common import CONFIG_FEATURES, STRUCT_FEATURES, load_v1, merge_v1, rebase


def main():
    feat, lab, ft, man = load_v1()
    df = merge_v1(feat, lab, ft)
    print("merged:", df.shape)

    # ---------- EXP-01 ----------
    from experiments import exp01_metrics as e1
    cfg = {"models": ["ridge", "hgb"], "grouped_seeds": 1,
           "scale_threshold": 16, "feature_tier": "full"}
    splits = list(e1.protocol_splits(df.head(40000), cfg))
    print("EXP-01 splits:", len(splits),
          {p: sum(1 for s in splits if s[0] == p) for p in
           ["grouped", "loso", "scale", "crosssrc"]})
    p, targets, tr, te, meta = splits[0]
    cols = e1._feature_cols(tr)
    from src.models import fit_predict, to_resource_space
    r = fit_predict(tr[cols], tr.logical_t_count.to_numpy(float), te[cols], "hgb", seed=0)
    yp = to_resource_space(r.y_pred_log, te.logical_t_count.to_numpy(float))
    fake = pd.DataFrame({"protocol": "grouped", "target": "logical_t_count",
                         "model": "hgb", "heldout": "",
                         "circuit_id": te.circuit_id.to_numpy(),
                         "y_true": te.logical_t_count.to_numpy(float), "y_pred": yp})
    print("EXP-01 metrics_table:", e1.metrics_table(fake).round(4).to_dict("records")[:1])
    lo, med, hi = e1.fast_cluster_bootstrap(fake, "mdale", n_boot=50, seed=1)
    print(f"EXP-01 bootstrap: [{lo:.4f},{med:.4f},{hi:.4f}]")
    z, zp, taus = e1.two_stage(fake, df.head(40000), cfg,
                               type("Ex", (), {"log": staticmethod(lambda s: None),
                                               "dir": Path("/tmp")})())
    print("EXP-01 two_stage rows:", len(z), "taus:", taus)

    # ---------- EXP-02 ----------
    from experiments import exp02_canonicalisation as e2
    from src.canonicalisation import process_one
    r0 = man.iloc[0]
    res = process_one((str(r0.circuit_id), str(rebase(r0.qasm_path)), str(r0.source)), 20)
    print("EXP-02 canonicalise:", res["log"]["transpile_success"],
          "semantic:", res["semantic"]["validation_success"],
          "hash:", str(res["log"]["canonical_hash"])[:12])
    cfeat = pd.DataFrame([{"circuit_id": str(r0.circuit_id), **res["features"]}])
    cols2, design = e2.build_design(df.head(5000), cfeat, "C1",
                                    type("Ex", (), {"log": staticmethod(lambda s: None)})())
    print("EXP-02 C1 design:", design.shape, "n_features:", len(cols2))
    from src.canonicalisation import drift_diagnostics
    dd = drift_diagnostics(feat.head(2000).assign(
        rz_count_orig=lambda x: x.rz_count_orig), ["rz_count_orig", "gate_count"])
    print("EXP-02 drift:", dd[["feature", "ks_stat", "wasserstein", "psi"]].round(3).to_dict("records"))

    # ---------- EXP-03 ----------
    from experiments import exp03_adaptation as e3
    pool, test = e3.freeze_target(df)
    print("EXP-03 frozen target: pool", len(pool), "test", len(test),
          "overlap", len(pool & test))

    # ---------- EXP-04 ----------
    from src.cost_model import decompose, extended_configs, qec_account
    from experiments import exp04_cost as e4
    task = (str(r0.circuit_id), str(rebase(r0.qasm_path)), str(r0.source))
    row = e4.measure_circuit(task, {"max_angles_per_circuit": 8,
                                    "training_amortisation_circuits": 1000}, 0)
    print("EXP-04 measured:", {k: round(float(v), 5) for k, v in row.items()
                               if isinstance(v, (int, float)) and k.endswith("time")})
    print("EXP-04 legal configs:", len(extended_configs(
        e4.EPS, e4.P_GRID, e4.BUDGET_GRID, e4.FACTORIES)))
    print("EXP-04 qec:", qec_account(1000, 100, 500, 10, 1e-3, 1e-6, 15))
    timing = pd.DataFrame([row, {**row, "repeat": 1}])
    work, agg, n_legal = e4.build_workloads(timing, {},
                                            type("Ex", (), {"log": staticmethod(lambda s: None)})())
    s, be = e4.summarise(work, type("Ex", (), {})())
    print("EXP-04 break-even:", be.to_dict("records"))

    # ---------- EXP-05 ----------
    from experiments import exp05_sensitivity as e5
    small_lab = lab.head(300)
    labels = e5.build_sensitivity_labels(small_lab, feat,
                                         type("Ex", (), {"log": staticmethod(lambda s: None)})(), {})
    print("EXP-05 labels:", labels.shape, "feasible:",
          int(labels.status.eq("feasible").sum()))
    class _Ex:
        @staticmethod
        def log(msg):
            pass

        @staticmethod
        def table(df, name):
            return Path("/tmp") / name

    cons = e5.physical_consistency(labels, _Ex())
    print("EXP-05 consistency:", cons[["check", "violations"]].to_dict("records"))
    print("SMOKE_EXPERIMENTS_OK")


if __name__ == "__main__":
    main()
