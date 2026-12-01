"""EXP-09 supplement: repeated model timing and offline/online cost split.

The frozen EXP-09 run charges a single median fit/predict time read from the
EXP-01 frozen predictions, and its stage times are EXP-04 medians only. This
supplement adds the operational cost breakdown the applicability claim needs:

  * repeated timing: fit, per-batch predict, model (de)serialisation are
    repeated ``N_FIT`` / ``N_PRED`` times; median, p90, p95, max and min are
    reported instead of one-shot medians.
  * offline / online split: one-off offline cost (feature preparation, fit,
    serialisation) is separated from the per-program online cost (parse,
    feature, model load, K-config batch prediction).
  * CPU vs GPU: the CUDA MLP is timed on the default device and on a
    CPU-forced variant; tree/ridge back-ends are CPU by construction.

The split and target match the EXP-01 cross-source protocol: train on
MQT Bench, evaluate on QCircuitBench, target ``logical_t_count``, full28
features. EXP-04 stage medians and repeat distribution are reused for the
circuit-level pipeline stages; model stage times here are freshly measured.
"""
from __future__ import annotations

import pickle
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import (EXTERNAL_SOURCE, V2RES, Experiment, exp_id,
                        get_feature_columns, load_v1, merge_v1, v1_inputs)
from src import models as M

EXP01_DIR = V2RES / "EXP01_metric_audit_v2_20261110"
EXP04_DIR = V2RES / "EXP04_cost_v2_20261110"
TARGET = "logical_t_count"
TIER = "full28"
K_GRID = [1, 10, 27, 100, 150]
AMORTISATION = [1, 10, 100, 1000]
N_FIT = 10
N_PRED = 20
STAGE_COLS = ["parse_time", "transpile_time", "raw_feature_time",
              "decompose_time", "accounting_time"]


def _sklearn_pipe(name: str, X_tr: pd.DataFrame, seed: int):
    est, device = M.build_estimator(name, seed)
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                           ("sc", StandardScaler())]), list(X_tr.columns))],
        remainder="drop")
    return Pipeline([("pre", pre), ("est", est)]), device


def _summary(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    if not len(arr):
        return {"n": 0, "median": np.nan, "p90": np.nan, "p95": np.nan,
                "max": np.nan, "min": np.nan, "mean": np.nan}
    return {"n": int(len(arr)), "median": float(np.median(arr)),
            "p90": float(np.quantile(arr, 0.9)),
            "p95": float(np.quantile(arr, 0.95)),
            "max": float(np.max(arr)), "min": float(np.min(arr)),
            "mean": float(np.mean(arr))}


def time_model(name: str, X_tr: pd.DataFrame, y_log: np.ndarray,
               X_te: pd.DataFrame, device_override: str | None,
               repeats: list[dict]) -> dict:
    """Fit/predict/serialize/load repeats for one back-end variant."""
    variant = name + ("_cpu" if device_override == "cpu" else "")
    fitted = None
    device = "cpu"

    def fresh_fit():
        nonlocal fitted, device
        if name == "mlp_gpu":
            est = M.TorchMLP(seed=0, device_override=device_override)
            t0 = time.perf_counter()
            est.fit(np.asarray(X_tr, dtype=np.float32), y_log)
            t1 = time.perf_counter()
            device = est.device
            fitted = est
            return t1 - t0
        pipe, device = _sklearn_pipe(name, X_tr, seed=0)
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_log)
        t1 = time.perf_counter()
        fitted = pipe
        return t1 - t0

    # Warm-up untimed fit so JIT / library lazy loading does not pollute repeats.
    fresh_fit()

    fit_times = []
    for r in range(N_FIT):
        fit_times.append(fresh_fit())
        repeats.append({"model": variant, "device": device, "stage": "fit",
                        "K": 0, "repeat": r, "seconds": fit_times[-1],
                        "serialized_bytes": np.nan})

    predict_by_k: dict[int, list[float]] = {k: [] for k in K_GRID}
    for k in K_GRID:
        slice_idx = list(range(min(k, len(X_te))))
        Xk = X_te.iloc[slice_idx]
        for r in range(N_PRED):
            t0 = time.perf_counter()
            _ = fitted.predict(np.asarray(Xk, dtype=np.float32)
                               if name == "mlp_gpu" else Xk)
            t1 = time.perf_counter()
            predict_by_k[k].append(t1 - t0)
            repeats.append({"model": variant, "device": device, "stage": "predict",
                            "K": k, "repeat": r, "seconds": t1 - t0,
                            "serialized_bytes": np.nan})

    ser_times, load_times, nbytes = [], [], np.nan
    for r in range(N_PRED):
        t0 = time.perf_counter()
        blob = pickle.dumps(fitted)
        t1 = time.perf_counter()
        _ = pickle.loads(blob)
        t2 = time.perf_counter()
        ser_times.append(t1 - t0)
        load_times.append(t2 - t1)
        nbytes = len(blob)
        repeats.append({"model": variant, "device": device,
                        "stage": "serialize", "K": 0, "repeat": r,
                        "seconds": t1 - t0, "serialized_bytes": nbytes})
        repeats.append({"model": variant, "device": device,
                        "stage": "load", "K": 0, "repeat": r,
                        "seconds": t2 - t1, "serialized_bytes": nbytes})

    summary = {"model": variant, "device": device,
               "fit": _summary(fit_times),
               "serialize": _summary(ser_times),
               "load": _summary(load_times),
               "serialized_bytes": nbytes}
    for k in K_GRID:
        summary[f"predict_K{k}"] = _summary(predict_by_k[k])
    return summary


def stage_summary() -> pd.DataFrame:
    t = pd.read_csv(EXP04_DIR / "circuit_timing.csv")
    ok = t[t.success == True]
    rows = []
    for c in STAGE_COLS:
        if c not in ok.columns:
            continue
        rows.append({"stage": c, **_summary(ok[c].to_numpy(dtype=float))})
    return pd.DataFrame(rows)


def main():
    ex = Experiment(
        exp_id("EXP09", "cost_timing"),
        {"config": {"target": TARGET, "feature_tier": TIER,
                    "k_grid": K_GRID, "amortisation": AMORTISATION,
                    "n_fit_repeats": N_FIT, "n_predict_repeats": N_PRED},
         "stage": "EXP-09 supplement: repeated timing and cost split"},
        inputs=v1_inputs() + [EXP04_DIR / "circuit_timing.csv"])
    ex.require_inputs()

    feat, lab, ft, man = load_v1()
    df = merge_v1(feat, lab, ft)
    cols = get_feature_columns(TIER, df)
    tr = df[df.source != EXTERNAL_SOURCE]
    te = df[df.source == EXTERNAL_SOURCE]
    X_tr, y_tr = tr[cols], tr[TARGET].to_numpy(dtype=float)
    X_te = te[cols]
    y_log = np.log1p(y_tr)
    ex.log(f"cross-source split: train={len(X_tr)} rows, test={len(X_te)} rows; "
           f"features={len(cols)}")

    repeats: list[dict] = []
    summaries: list[dict] = []
    for name in M.available_models():
        ex.log(f"timing {name} ...")
        try:
            summaries.append(time_model(name, X_tr, y_log, X_te, None, repeats))
        except Exception as exc:
            ex.log(f"  SKIP {name}: {type(exc).__name__}: {exc}")
        if name == "mlp_gpu":
            try:
                ex.log("timing mlp_gpu forced CPU variant ...")
                summaries.append(time_model(name, X_tr, y_log, X_te, "cpu",
                                            repeats))
            except Exception as exc:
                ex.log(f"  SKIP mlp_cpu: {type(exc).__name__}: {exc}")

    rep_df = pd.DataFrame(repeats)
    ex.table(rep_df, "model_timing_repeats.csv")

    # Summary table: one row per model x device x stage x K.
    sum_rows = []
    for s in summaries:
        base = {"model": s["model"], "device": s["device"],
                "serialized_bytes": s["serialized_bytes"]}
        for stage in ("fit", "serialize", "load"):
            row = {**base, "stage": stage, "K": 0, **s[stage]}
            sum_rows.append(row)
        for k in K_GRID:
            row = {**base, "stage": "predict", "K": k,
                   **s[f"predict_K{k}"]}
            sum_rows.append(row)
    sum_df = pd.DataFrame(sum_rows)
    ex.table(sum_df, "model_timing_summary.csv")

    stg = stage_summary()
    ex.table(stg, "stage_timing_summary.csv")
    st = {r.stage: r.median for r in stg.itertuples()}

    # Offline / online decomposition per model, amortisation horizon and K.
    def stat(model: str, stage: str, k: int = 0) -> float:
        hit = sum_df[(sum_df.model == model) & (sum_df.stage == stage)
                     & (sum_df.K == k)]
        return float(hit["median"].iloc[0]) if len(hit) else np.nan

    decomp_rows = []
    for s in summaries:
        model = s["model"]
        fit_med = s["fit"]["median"]
        load_med = s["load"]["median"]
        per_row = {k: (s[f"predict_K{k}"]["median"] / k if k else np.nan)
                   for k in K_GRID}
        predict_steady = per_row[K_GRID[-1]]
        for amort in AMORTISATION:
            for k in K_GRID:
                predict_batch = s[f"predict_K{k}"]["median"]
                offline = (st.get("raw_feature_time", 0.0) + fit_med
                           + s["serialize"]["median"])
                online = (st.get("parse_time", 0.0)
                          + st.get("raw_feature_time", 0.0)
                          + load_med + predict_batch)
                a_full = (st.get("parse_time", 0.0)
                          + st.get("transpile_time", 0.0)
                          + k * (st.get("decompose_time", 0.0)
                                 + st.get("accounting_time", 0.0)))
                b_reuse = (st.get("parse_time", 0.0)
                           + st.get("transpile_time", 0.0)
                           + st.get("decompose_time", 0.0)
                           + k * st.get("accounting_time", 0.0))
                c_raw = (st.get("parse_time", 0.0)
                         + st.get("raw_feature_time", 0.0)
                         + fit_med / amort + load_med + predict_batch)
                c_full = (st.get("parse_time", 0.0)
                          + st.get("transpile_time", 0.0)
                          + st.get("raw_feature_time", 0.0)
                          + st.get("decompose_time", 0.0)
                          + fit_med / amort + load_med + predict_batch)
                decomp_rows.append({
                    "model": model, "amortisation_N": amort, "K": k,
                    "offline_one_off_seconds": offline,
                    "online_per_program_seconds": online,
                    "predict_per_row_seconds": per_row[k],
                    "fit_amortised_seconds": fit_med / amort,
                    "A_full": a_full, "B_reuse": b_reuse,
                    "C_surrogate_raw": c_raw, "C_surrogate_full": c_full,
                    "speedup_raw_vs_A": a_full / c_raw if c_raw else np.nan,
                    "speedup_full_vs_A": a_full / c_full if c_full else np.nan})
    decomp_df = pd.DataFrame(decomp_rows)
    ex.table(decomp_df, "cost_decomposition.csv")

    ex.save_metrics(
        target=TARGET, feature_tier=TIER, k_grid=K_GRID,
        amortisation=AMORTISATION, n_fit_repeats=N_FIT,
        n_predict_repeats=N_PRED,
        models=[s["model"] for s in summaries],
        devices={s["model"]: s["device"] for s in summaries},
        stage_timing=stg.to_dict("records"),
        model_summary=sum_df.to_dict("records"),
        cost_decomposition=decomp_df.to_dict("records"),
        caveat=("Repeated timing on the EXP-01 cross-source split (train MQT, "
                "test QCB, T-count, full28). Fit repeats refit on the same "
                "34,182-row training set; predict repeats slice the first K "
                "test rows; serialisation pickles the fitted back-end. Stage "
                "times reuse EXP-04 medians and repeat distribution. Offline "
                "cost covers feature preparation, fit and serialisation; "
                "online cost covers parse, feature, model load and the "
                "K-config batch prediction. The CPU MLP variant forces the "
                "torch device to CPU; ridge/RF/HGB/XGB are CPU estimators by "
                "construction. Timings are host-dependent and must not be read "
                "as hardware-execution time for the physical resource "
                "estimation itself."))
    ex.finalize()
    print("\n=== MODEL TIMING SUMMARY (median seconds) ===")
    cols = ["model", "device", "stage", "K", "n", "median", "p90", "max"]
    print(sum_df[cols].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
