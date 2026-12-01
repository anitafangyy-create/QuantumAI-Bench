"""EXP-09b: break-even as a band, not a point.

Motivation (reviewer point P-3 from the ACM TQC round).  EXP-09 quotes a single
integer per model ("K = 17--19") although three defensible choices move it:

  1. *training cost*: EXP-01's median batch fit, or the dedicated repeat-timing
     run's 10th/50th/90th percentile;
  2. *inference cost*: EXP-01's batched predict time divided by test rows
     (per-row, amortised) or the dedicated run's per-call predict time at
     K = 150 divided by K (per-configuration, call overhead included);
  3. *pipeline stage costs*: EXP-04 medians -- held fixed here, so the reported
     band is a lower bound on the true spread rather than an invented one.

The experiment enumerates every combination, records the resulting break-even
for each model / baseline / surrogate / amortisation horizon, and reports the
min--max envelope.  The manuscript quotes the envelope.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import V2RES, Experiment, exp_id

EXP01_DIR = V2RES / "EXP01_metric_audit_v2_20261110"
EXP04_DIR = V2RES / "EXP04_cost_v2_20261110"
TIMING_DIR = V2RES / "EXP09_cost_timing_v2_20261130"
K_MAX = 150
AMORTISATION = [1, 10, 100, 1000]
QUANTILES = {"p10": 0.10, "median": 0.50, "p90": 0.90}
PREDICT_K = 150
DEVICE_PREFERENCE = {"mlp_gpu": "cuda", "mlp_gpu_cpu": "cpu"}


def stage_medians() -> dict:
    t = pd.read_csv(EXP04_DIR / "circuit_timing.csv")
    ok = t[t.success == True]  # noqa: E712
    return {c: float(ok[c].median()) for c in
            ("parse_time", "transpile_time", "raw_feature_time",
             "decompose_time", "accounting_time")}


def exp01_times() -> pd.DataFrame:
    """Convention A for inference, and the batch-fit reference for training."""
    p = EXP01_DIR / "predictions_all.parquet"
    d = pd.read_parquet(p)
    cs = d[(d.protocol == "crosssrc") & (d.target == "logical_t_count")]
    rows = []
    for model, g in cs.groupby("model"):
        n = len(g)
        rows.append({"model": model, "n_test_rows": n,
                     "fit": float(g.fit_seconds.median()),
                     "infer": float(g.predict_seconds.median()) / n,
                     "source": "EXP-01 batch"})
    return pd.DataFrame(rows)


def dedicated_times() -> pd.DataFrame:
    """Convention B for inference, with per-quantile training cost."""
    r = pd.read_csv(TIMING_DIR / "model_timing_repeats.csv")
    rows = []
    for model, g in r.groupby("model"):
        dev = DEVICE_PREFERENCE.get(model)
        if dev is not None:
            g = g[g.device == dev]
        fit = g[(g.stage == "fit") & (g.K == 0)].seconds
        pred = g[(g.stage == "predict") & (g.K == PREDICT_K)].seconds
        for qname, q in QUANTILES.items():
            rows.append({"model": model,
                         "fit": float(fit.quantile(q)),
                         "infer": float(pred.quantile(q) / PREDICT_K),
                         "source": f"EXP-09 repeat {qname}"})
    return pd.DataFrame(rows)


def pipeline_times(K: int, stage: dict, train: float, infer: float,
                   amort: int) -> dict:
    parse, transpile = stage["parse_time"], stage["transpile_time"]
    raw_feat, decomp = stage["raw_feature_time"], stage["decompose_time"]
    account = stage["accounting_time"]
    train_charge = train / amort
    return {
        "A_full": parse + transpile + K * (decomp + account),
        "B_reuse": parse + transpile + decomp + K * account,
        "C_surrogate_raw": parse + raw_feat + train_charge + K * infer,
        "C_surrogate_full": parse + transpile + raw_feat + decomp
                            + train_charge + K * infer,
    }


def break_even(stage, train, infer, amort, baseline, surrogate):
    for K in range(1, K_MAX + 1):
        t = pipeline_times(K, stage, train, infer, amort)
        if t[surrogate] < t[baseline]:
            return K
    return None


def main() -> None:
    inputs = [EXP04_DIR / "circuit_timing.csv",
              TIMING_DIR / "model_timing_repeats.csv",
              EXP01_DIR / "predictions_all.parquet"]
    ex = Experiment(exp_id("EXP09b", "break_even_band"),
                    {"config": {"K_max": K_MAX, "amortisation": AMORTISATION,
                                "quantiles": QUANTILES, "predict_K": PREDICT_K,
                                "stage_source": "EXP-04 medians (fixed)",
                                "fit_sources": ["EXP-01 batch", "EXP-09 repeat"],
                                "infer_sources": ["EXP-01 per-row",
                                                  "EXP-09 per-call"]},
                     "stage": "EXP-09b"}, inputs=inputs)
    stage = stage_medians()
    a = exp01_times()
    b = dedicated_times()
    times = pd.concat([a, b], ignore_index=True)
    ex.log("EXP-04 stage medians: " + ", ".join(f"{k}={v:.5f}" for k, v in stage.items()))
    ex.log("timing inputs:\n" + times.to_string(index=False))
    ex.table(times, "timing_inputs.csv")

    rows = []
    for model, g in times.groupby("model"):
        for _, t in g.iterrows():
            for amort in AMORTISATION:
                for base in ("A_full", "B_reuse"):
                    for surro in ("C_surrogate_raw", "C_surrogate_full"):
                        rows.append({
                            "model": model, "timing_source": t.source,
                            "fit_seconds": t.fit, "infer_seconds": t.infer,
                            "amortisation_N": amort, "baseline": base,
                            "surrogate": surro,
                            "break_even_K": break_even(stage, t.fit, t.infer,
                                                       amort, base, surro),
                            "K_max_searched": K_MAX})
    be = pd.DataFrame(rows)
    ex.table(be, "break_even_all_combinations.csv")

    env = (be.groupby(["model", "amortisation_N", "baseline", "surrogate"])
           .agg(K_min=("break_even_K", "min"),
                K_max=("break_even_K", "max"),
                n_combinations=("break_even_K", "size"),
                n_never=("break_even_K", lambda s: int(s.isna().sum())))
           .reset_index())
    env["never_breaks_even_within_K"] = env.K_min.isna()
    env["K_range"] = [
        "none<=%d" % K_MAX if never else f"{int(lo)}--{int(hi)}"
        for lo, hi, never in zip(env.K_min, env.K_max,
                                 env.never_breaks_even_within_K)]
    ex.table(env, "break_even_envelope.csv")
    n1 = env[(env.amortisation_N == 1) & (env.baseline == "A_full")]
    ex.log("envelope, N=1, baseline A_full:\n" + n1.to_string(index=False))

    ex.save_metrics(
        stage_medians=stage,
        envelope_N1_vs_A_full=n1.to_dict("records"),
        envelope=env.to_dict("records"),
        caveat=("Break-even is a modelled estimate, not an end-to-end "
                "measurement. Pipeline stage costs are EXP-04 medians measured "
                "in a separate timing run and are held fixed here, so the "
                "reported interval bounds only the training/inference "
                "component of the uncertainty -- not host, stage costs, or "
                "surrogate accuracy. Training and inference each enter under "
                "two conventions (EXP-01 batch medians vs EXP-09 repeat-timing "
                "percentiles), and the envelope spans all of them."))
    ex.finalize()
    print("\n=== envelope N=1, baseline A_full ===")
    print(n1[["model", "surrogate", "K_range", "n_combinations"]].to_string(index=False))


if __name__ == "__main__":
    main()
