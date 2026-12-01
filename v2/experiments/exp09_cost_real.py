"""EXP-09: real-cost break-even sensitivity (P2-2).

EXP-04 charges training through a one-off linear-algebra proxy amortised over
1,000 circuits, and inference through a dummy-weight matrix multiply. This
experiment replaces those two stages with the *measured* fit/predict times
recorded in EXP-01's frozen predictions, and recomputes break-even under two
bookkeeping assumptions:

  * amortised: a trained model is reused across N future programs
    (N = 1, 10, 100, 1000); training is charged as T_train / N per program.
  * per-program retrain (N = 1): the full fit time is charged to every new
    program, the pessimistic boundary.

Per-stage fixed costs (parse, transpile, raw feature, decomposition,
accounting) remain the measured EXP-04 medians. The model inference time is the
measured EXP-01 predict time divided by the number of test rows it covered.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import V2RES, Experiment, exp_id

EXP01_DIR = V2RES / "EXP01_metric_audit_v2_20261110"
EXP04_DIR = V2RES / "EXP04_cost_v2_20261110"
K_GRID = [1, 10, 27, 100, 150]
AMORTISATION = [1, 10, 100, 1000]
TARGET = "logical_t_count"


def real_model_times() -> pd.DataFrame:
    p = EXP01_DIR / "predictions_all.parquet"
    d = pd.read_parquet(p)
    cs = d[(d.protocol == "crosssrc") & (d.target == TARGET)]
    rows = []
    for model, g in cs.groupby("model"):
        n = len(g)
        rows.append({
            "model": model,
            "fit_seconds_median": float(g.fit_seconds.median()),
            "predict_total_seconds_median": float(g.predict_seconds.median()),
            "n_test_rows": int(n),
            "predict_seconds_per_row": float(g.predict_seconds.median() / n),
        })
    return pd.DataFrame(rows)


def stage_medians() -> dict:
    t = pd.read_csv(EXP04_DIR / "circuit_timing.csv")
    ok = t[t.success == True]
    cols = ["parse_time", "transpile_time", "raw_feature_time",
            "decompose_time", "accounting_time", "inference_time",
            "model_training_time"]
    return {c: float(ok[c].median()) for c in cols if c in ok.columns}


def pipeline_times(K: int, stage: dict, train: float, infer: float,
                   amort: int) -> dict:
    parse = stage["parse_time"]
    transpile = stage.get("transpile_time", 0.0)
    raw_feat = stage["raw_feature_time"]
    decomp = stage["decompose_time"]
    account = stage.get("accounting_time", stage.get("inference_time", 0.0))
    train_charge = train / amort
    a = parse + transpile + K * (decomp + account)
    b = parse + transpile + decomp + K * account
    c_raw = parse + raw_feat + train_charge + K * infer
    c_full = parse + transpile + raw_feat + decomp + train_charge + K * infer
    return {"A_full": a, "B_reuse": b, "C_surrogate_raw": c_raw,
            "C_surrogate_full": c_full}


def break_even(Ks, stage, train, infer, amort, baseline, surrogate):
    """First K at which one named surrogate beats one named baseline.

    The synthesis-free raw surrogate and the decomposition-aware full
    surrogate are judged independently: a combined OR rule would not answer
    which surrogate, if either, actually breaks even.
    """
    for K in Ks:
        t = pipeline_times(K, stage, train, infer, amort)
        if t[surrogate] < t[baseline]:
            return K
    return None


def main():
    inputs = [EXP01_DIR / "predictions_all.parquet",
              EXP04_DIR / "circuit_timing.csv"]
    ex = Experiment(exp_id("EXP09", "cost_real"),
                    {"config": {"K_grid": K_GRID, "amortisation": AMORTISATION,
                                "target": TARGET}, "stage": "EXP-09"},
                    inputs=inputs)
    mt = real_model_times()
    stage = stage_medians()
    ex.log(f"EXP-04 stage medians: " + ", ".join(f"{k}={v:.5f}" for k, v in stage.items()))
    ex.log("real model times:\n" + mt.round(5).to_string(index=False))

    time_rows, be_rows = [], []
    Ks = sorted(set(K_GRID + list(range(1, 151))))
    for _, m in mt.iterrows():
        train = m.fit_seconds_median
        infer = m.predict_seconds_per_row
        for amort in AMORTISATION:
            for K in K_GRID:
                t = pipeline_times(K, stage, train, infer, amort)
                for pipe, total in t.items():
                    time_rows.append({"model": m.model, "amortisation_N": amort,
                                      "K": K, "pipeline": pipe, "total_time": total,
                                      "speedup_vs_A": t["A_full"] / total if total else np.nan})
            for base in ["A_full", "B_reuse"]:
                for surrogate in ["C_surrogate_raw", "C_surrogate_full"]:
                    be = break_even(Ks, stage, train, infer, amort, base, surrogate)
                    be_rows.append({"model": m.model, "amortisation_N": amort,
                                    "baseline": base, "surrogate": surrogate,
                                    "break_even_K": be if be else "none<=150",
                                    "real_train_seconds": train,
                                    "real_infer_per_row": infer})
    times = pd.DataFrame(time_rows)
    be = pd.DataFrame(be_rows)
    ex.table(times, "real_cost_times.csv")
    ex.table(be, "real_break_even.csv")
    ex.table(mt, "real_model_times.csv")

    # Proxy vs real training comparison
    proxy_train_amort = stage.get("model_training_time", np.nan) / 1000
    ex.save_metrics(
        stage_medians=stage,
        proxy_training_amortised_per_circuit=proxy_train_amort,
        real_model_times=mt.to_dict("records"),
        break_even=be.to_dict("records"),
        caveat=("Real fit/predict times come from EXP-01 cross-source runs on "
                "the merged feasible grid; per-row inference divides total "
                "predict time by test rows. Accounting stage time is taken "
                "from EXP-04. Break-even is reported per amortisation horizon "
                "and independently for the synthesis-free raw surrogate and "
                "the decomposition-aware full surrogate; the two surrogates "
                "are not combined by an OR rule. The break-even point depends "
                "on training-cost amortisation: under substantial cross-program "
                "amortisation a surrogate may break even at a single query, "
                "while per-program retraining (N=1) shifts the break-even point "
                "to larger workloads."))
    ex.finalize()
    print("\n=== REAL MODEL TIMES ===")
    print(mt.round(5).to_string(index=False))
    print("\n=== REAL BREAK-EVEN K ===")
    print(be.to_string(index=False))


if __name__ == "__main__":
    main()
