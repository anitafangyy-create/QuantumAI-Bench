"""Fast environment smoke test: every model backend, metrics and canonicalisation."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src import metrics as M
from src.common import CONFIG_FEATURES, STRUCT_FEATURES, load_v1, merge_v1, rebase
from src.models import MODEL_NAMES, fit_predict, to_resource_space


def main():
    feat, lab, ft, man = load_v1()
    df = merge_v1(feat, lab, ft)
    print("merged rows:", len(df), "circuits:", df.circuit_id.nunique())
    cols = [c for c in STRUCT_FEATURES + CONFIG_FEATURES if c in df.columns]
    sub = df[df.source != "qcircuitbench"].head(1500)
    te = df[df.source == "qcircuitbench"].head(400)
    ytr = sub.logical_t_count.to_numpy(dtype=float)
    yte = te.logical_t_count.to_numpy(dtype=float)
    for name in MODEL_NAMES:
        try:
            r = fit_predict(sub[cols], ytr, te[cols], name, seed=0)
            yp = to_resource_space(r.y_pred_log, yte)
            m = M.all_metrics(yte, yp)
            print(f"  {name:8s} device={r.device:6s} fit={r.fit_seconds:.3f}s "
                  f"mdale={m['mdale']:.4f} mdape={m['mdape_pct']:.2f} f10={m['f10_rate']:.3f}")
        except Exception as exc:
            print(f"  {name:8s} FAILED {type(exc).__name__}: {exc}")
    # canonicalisation on one qasm + one qpy
    from src.canonicalisation import canonical_hash, circuit_features, load_circuit, process_one
    r = man.iloc[0]
    p = rebase(r.qasm_path)
    out = process_one((str(r.circuit_id), str(p), str(r.source)), 20)
    print("canonicalise:", out["log"]["transpile_success"],
          "orig gates", out["log"]["original_gate_count"],
          "canonical gates", out["log"]["canonical_gate_count"],
          "semantic", out["semantic"]["validation_method"],
          out["semantic"]["validation_success"], "error", out["log"]["error"][:80])
    if out["features"]:
        print("canonical descriptors:", len(out["features"]),
              "rz_count_orig =", out["features"].get("rz_count_orig"))
    # cluster bootstrap sanity
    g = pd.DataFrame({"circuit_id": np.repeat(np.arange(50), 3),
                      "y_true": np.tile([10.0, 100.0, 1000.0], 50),
                      "y_pred": np.tile([11.0, 120.0, 900.0], 50)})
    lo, med, hi = M.bootstrap_for_metric(g, "mdale", n_boot=200, seed=1)
    print(f"bootstrap CI: [{lo:.5f}, {med:.5f}, {hi:.5f}]")
    print("SMOKE_OK")


if __name__ == "__main__":
    main()
