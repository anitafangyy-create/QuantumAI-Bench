"""EXP-14: Top-K configuration-selection regret (read-only on frozen EXP-05).

A resource surrogate is ultimately used to *choose* a configuration, not just
to score a fixed row. For every held-out circuit we pool its physical
configurations (error rate x budget x factory, across synthesis-epsilon
variants) and ask how well the model's cheapest-K ranking agrees with the
oracle ranking from true resources:

  * overlap@K   : fraction of the oracle top-K also selected by the model;
  * ratio@K     : mean true resource of the model top-K / oracle top-K mean;
  * excess@K    : ratio@K - 1 (regret over the oracle choice);
  * hit@1       : whether the model's cheapest pick is the oracle cheapest.

This is a selection/decision metric complementary to row-wise error
(EXP-01/05). It replays the frozen EXP-05 HGB predictions together with the
EXP-05 GPU supplement backends (ridge/rf/xgb/mlp) refit on the identical
frozen partition; if that supplement directory is absent, only frozen HGB is
used.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import V2RES, Experiment, exp_id
from src import metrics as M

EXP05_DIR = V2RES / "EXP05_sensitivity_v2_20261110"
PREDS = EXP05_DIR / "sensitivity_predictions.csv"
SUPPLEMENT_GLOB = "EXP05_sensitivity_gpu_v2_*"
KS = [1, 3, 5, 10]


def latest_supplement_dir() -> Path | None:
    """Newest EXP-05 GPU supplement directory, if present on disk."""
    cands = sorted(V2RES.glob(SUPPLEMENT_GLOB))
    for d in reversed(cands):
        if ((d / "supplement_predictions.parquet").exists()
                or (d / "supplement_predictions.csv").exists()):
            return d
    return None


def _read_preds(p: Path) -> pd.DataFrame:
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
FLOOR = {"physical_qubits": 1.0, "runtime_seconds": 1e-9}
N_BOOT = int(os.environ.get("QAIB_N_BOOT", "100"))
SEED = 0


def circuit_records(g: pd.DataFrame, target: str) -> list[dict]:
    yt = g.y_true.to_numpy(dtype=float)
    yp = g.y_pred.to_numpy(dtype=float)
    n = len(yt)
    floor = FLOOR.get(target, 1.0)
    order_t = np.argsort(yt, kind="stable")
    order_p = np.argsort(yp, kind="stable")
    if n > 5 and np.std(yt) > 0 and np.std(yp) > 0:
        rho = spearmanr(yt, yp).statistic
    else:
        rho = np.nan
    rec: dict = {"circuit_id": g.circuit_id.iloc[0], "n_candidates": n,
                 "spearman_within_circuit": float(rho) if np.isfinite(rho) else None}
    oracle1 = {order_t[0]}
    rec["hit1"] = bool(order_p[0] in oracle1)
    for k in KS:
        if n < k:
            rec[f"overlap_{k}"] = np.nan
            rec[f"ratio_{k}"] = np.nan
            rec[f"excess_{k}"] = np.nan
            continue
        ot = set(order_t[:k])
        op = set(order_p[:k])
        oracle_mean = max(float(np.mean(yt[list(ot)])), floor)
        selected_mean = float(np.mean(yt[list(op)]))
        rec[f"overlap_{k}"] = len(ot & op) / k
        rec[f"ratio_{k}"] = selected_mean / oracle_mean
        rec[f"excess_{k}"] = selected_mean / oracle_mean - 1.0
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
        exp_id("EXP14", "topk_regret"),
        {"config": {"ks": KS, "n_boot": N_BOOT, "seed": SEED,
                    "source": str(PREDS.relative_to(Path(__file__).resolve().parents[2])),
                    "supplement": (str(supp.relative_to(
                        Path(__file__).resolve().parents[2])) if supp else None)},
         "stage": "EXP-14"},
        inputs=inputs,
    )
    ex.require_inputs()
    frames = [pd.read_csv(PREDS)]
    supp_models: set[str] = set()
    if supp is not None:
        sdf = _read_preds(supp)
        supp_models = set(sdf.model.unique())
        # Supplement refits the identical partition; prefer its rows for every
        # back-end it covers, so frozen HGB is not double-counted.
        frames[0] = frames[0][~frames[0].model.isin(supp_models)]
        frames.append(sdf)
        ex.log(f"loaded GPU supplement backends {sorted(supp_models)} from {supp.name}")
    d = pd.concat(frames, ignore_index=True)
    d = d[np.isfinite(d.y_true) & np.isfinite(d.y_pred)]
    ex.log(f"loaded {len(d)} finite predictions from EXP-05 "
           f"(models: {sorted(d.model.unique())})")

    circuit_rows, summary_rows = [], []
    boot_groups = []
    keys = ["feature_tier", "split", "target", "model"]
    for key, model in d.groupby(keys, sort=True):
        tier, split, target, model_name = key
        recs = [circuit_records(g, target) for _, g in model.groupby("circuit_id")]
        cdf = pd.DataFrame(recs)
        cdf["feature_tier"], cdf["split"] = tier, split
        cdf["target"], cdf["model"] = target, model_name
        circuit_rows.append(cdf)

        for k in KS:
            ov = cdf[f"overlap_{k}"].dropna()
            ratio = cdf[f"ratio_{k}"].dropna()
            excess = cdf[f"excess_{k}"].dropna()
            summary_rows.append({
                "feature_tier": tier, "split": split, "target": target,
                "model": model_name, "k": k, "n_circuits": int(len(cdf)),
                "n_candidates_median": float(cdf.n_candidates.median()),
                "overlap_median": float(ov.median()) if len(ov) else None,
                "overlap_mean": float(ov.mean()) if len(ov) else None,
                "ratio_median": float(ratio.median()) if len(ratio) else None,
                "ratio_mean": float(ratio.mean()) if len(ratio) else None,
                "excess_median": float(excess.median()) if len(excess) else None,
                "excess_mean": float(excess.mean()) if len(excess) else None,
                "excess_p90": float(excess.quantile(0.9)) if len(excess) else None,
                "hit1_rate": float(cdf.hit1.mean()) if k == 1 else None,
                "spearman_median": (float(cdf.spearman_within_circuit.median())
                                    if cdf.spearman_within_circuit.notna().any() else None),
            })
        # Circuit-cluster bootstrap on the K=1 selection regret.
        b1 = cdf[["circuit_id", "excess_1", "overlap_1"]].dropna()
        if len(b1) >= 5:
            for metric, col in [("excess_1", "excess_1"), ("overlap_1", "overlap_1")]:
                lo, med, hi = M.cluster_bootstrap(
                    b1, lambda fr, c=col: float(fr[c].median()),
                    n_boot=N_BOOT, seed=SEED, cluster_col="circuit_id")
                boot_groups.append({"feature_tier": tier, "split": split,
                                    "target": target, "model": model_name, "metric": metric,
                                    "n_boot": N_BOOT, "cluster": "circuit_id",
                                    "seed": SEED, "estimate": med,
                                    "ci_lower": lo, "ci_upper": hi})

    circuit_df = pd.concat(circuit_rows, ignore_index=True)
    summary_df = pd.DataFrame(summary_rows)
    boot_df = pd.DataFrame(boot_groups)
    ex.table(circuit_df, "topk_regret_circuit.csv")
    ex.table(summary_df, "topk_regret_summary.csv")
    ex.table(boot_df, "bootstrap_ci.csv")

    ex.save_metrics(
        ks=KS, n_boot=N_BOOT, seed=SEED,
        summary=summary_df.to_dict("records"),
        bootstrap_ci=boot_df.to_dict("records"),
        n_circuits=int(circuit_df.circuit_id.nunique()),
        caveat=("Replay of frozen EXP-05 HGB predictions plus the EXP-05 GPU "
                "supplement backends refit on the identical frozen partition; "
                "if the supplement is absent only frozen HGB is present. The "
                "configuration pool mixes synthesis-epsilon "
                "variants whose epsilon identity is not carried in the frozen "
                "prediction CSV, so a selected candidate cannot be traced to a "
                "specific epsilon. runtime_seconds is an analytic label, not a "
                "measured runtime. excess@K = selected mean true resource / "
                "oracle top-K mean - 1; values near 0 mean the model ranking "
                "approximates the oracle configuration choice."))
    ex.finalize()

    print("\n=== TOP-K REGRET (excess median, physical_qubits) ===")
    pq = summary_df[summary_df.target == "physical_qubits"]
    print(pq.pivot_table(index=["feature_tier", "split"], columns="k",
                         values="excess_median").round(4).to_string())
    print("\n=== overlap@K (physical_qubits) ===")
    print(pq.pivot_table(index=["feature_tier", "split"], columns="k",
                         values="overlap_median").round(3).to_string())


if __name__ == "__main__":
    main()
