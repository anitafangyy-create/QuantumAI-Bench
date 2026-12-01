"""EXP-05 GPU supplement: back-fill the physical-layer backends missing from
the frozen EXP-05 run (which stored ridge/rf/hgb metrics and HGB row
predictions only).

This script is read-only against the frozen EXP-05 directory: it reloads the
frozen ``sensitivity_labels.parquet``, reproduces the same feasible set, the
same circuit-level subsampling (seed 42) and the same two splits
(``grouped_by_circuit`` 70/30 GroupShuffleSplit seed 42;
``heldout_config_extremes`` p=2e-3 / budget=1e-2 held out), then fits every
backend returned by ``available_models()`` on that identical partition. New
row predictions and supplement metrics go to a separate dated directory; the
frozen EXP-05 outputs are never overwritten.

The refit HGB back-end is used as a reproduction check against the frozen
HGB predictions; ridge/rf refits reproduce the frozen metrics, while xgb and
the CUDA MLP are genuinely new physical-layer rows used by EXP-14's
multi-backend Top-K regret replay.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import (CONFIG_FEATURES, Experiment, V2RES, exp_id,
                        feature_tier_columns, load_v1, v1_inputs)
from src import metrics as M
from src.models import available_models, fit_predict, to_resource_space

EXP05_DIR = V2RES / "EXP05_sensitivity_v2_20261110"
LABELS = EXP05_DIR / "sensitivity_labels.parquet"
FROZEN_PREDS = EXP05_DIR / "sensitivity_predictions.csv"
CLIP_FLOOR = {"physical_qubits": 1.0, "runtime_seconds": 1e-9}
MAX_TRAIN_ROWS = 400_000
SEED = 42
TIERS = ("raw22", "full28")
TARGETS = ("physical_qubits", "runtime_seconds")


def _subsample(ok: pd.DataFrame) -> pd.DataFrame:
    """Mirror EXP-05 train_physical's circuit-level subsampling (seed 42)."""
    if MAX_TRAIN_ROWS and len(ok) > MAX_TRAIN_ROWS:
        rng = np.random.default_rng(SEED)
        ids = ok.circuit_id.unique()
        keep = set(rng.choice(ids,
                              size=max(1, int(len(ids) * MAX_TRAIN_ROWS / len(ok))),
                              replace=False))
        ok = ok[ok.circuit_id.isin(keep)].copy()
    return ok


def _splits(ok: pd.DataFrame) -> dict:
    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=SEED)
    tr_i, te_i = next(gss.split(ok, groups=ok.circuit_id))
    hold = (ok.physical_error_rate == 2e-3) | (ok.logical_error_budget == 1e-2)
    return {
        "grouped_by_circuit": (ok.iloc[tr_i], ok.iloc[te_i]),
        "heldout_config_extremes": (ok[~hold], ok[hold]),
    }


def main():
    ex = Experiment(
        exp_id("EXP05", "sensitivity_gpu"),
        {"config": {"max_train_rows": MAX_TRAIN_ROWS, "seed": SEED,
                    "models": available_models(),
                    "source_labels": str(LABELS.relative_to(
                        Path(__file__).resolve().parents[2]))},
         "stage": "EXP-05 GPU supplement"},
        inputs=[LABELS, FROZEN_PREDS] + v1_inputs(),
    )
    ex.require_inputs()
    ex.log(f"available backends: {available_models()}")

    feat, _, _, _ = load_v1()
    labels = pd.read_parquet(LABELS)
    ok = labels[labels.status == "feasible"].copy()
    ok["log_p"] = np.log10(ok.physical_error_rate)
    ok["log_budget"] = np.log10(ok.logical_error_budget)
    ok["log_epsilon"] = np.log10(ok.synthesis_epsilon)
    ok = _subsample(ok)
    ex.log(f"subsampled to {len(ok)} rows / {ok.circuit_id.nunique()} circuits")

    metrics_rows, pred_parts = [], []
    for tier in TIERS:
        cols = [c for c in feature_tier_columns(tier, with_config=False)
                if c in feat.columns]
        base = ok.merge(feat[["circuit_id"] + cols].drop_duplicates("circuit_id"),
                        on="circuit_id", how="inner")
        xcols = cols + CONFIG_FEATURES + ["factory_patches"]
        for split_name, (tr, te) in _splits(base).items():
            for target in TARGETS:
                for model in available_models():
                    try:
                        r = fit_predict(tr[xcols], tr[target].to_numpy(dtype=float),
                                        te[xcols], model, seed=0)
                    except Exception as exc:  # noqa: BLE001
                        ex.log(f"  SKIP {tier}/{split_name}/{target}/{model}: {exc}")
                        continue
                    yt = te[target].to_numpy(dtype=float)
                    yp = to_resource_space(r.y_pred_log, yt)
                    rec = {"feature_tier": tier, "split": split_name,
                           "target": target, "model": model,
                           "n_train": int(len(tr)), "n_test": int(len(te))}
                    rec.update(M.all_metrics(yt, yp,
                                            clipped_floor=CLIP_FLOOR[target]))
                    tmp = pd.DataFrame({
                        "cfg": (te.physical_error_rate.astype(str) + "_"
                                + te.logical_error_budget.astype(str) + "_"
                                + te.factory_id.astype(str)),
                        "y": yt, "p": yp})
                    sp = [spearmanr(g.y, g.p).statistic for _, g in tmp.groupby("cfg")
                          if len(g) > 5]
                    rec["spearman_mean"] = float(np.nanmean(sp)) if sp else None
                    rec["worst_relative_underestimate_pct"] = float(np.max(
                        np.maximum(0, (tmp.y - tmp.p) / np.maximum(tmp.y, 1e-9)) * 100))
                    metrics_rows.append(rec)
                    pred_parts.append(pd.DataFrame({
                        "feature_tier": tier, "split": split_name, "target": target,
                        "model": model, "circuit_id": te.circuit_id.to_numpy(),
                        "physical_error_rate": te.physical_error_rate.to_numpy(),
                        "logical_error_budget": te.logical_error_budget.to_numpy(),
                        "factory_id": te.factory_id.to_numpy(),
                        "y_true": yt, "y_pred": yp}))
                    ex.log(f"  {tier}/{split_name}/{target}/{model}: "
                           f"MdALEclip={rec['mdale_clipped']:.4f} "
                           f"({len(te)} test rows, {r.device})")

    metrics_df = pd.DataFrame(metrics_rows)
    preds_df = pd.concat(pred_parts, ignore_index=True) if pred_parts else pd.DataFrame()
    ex.table(metrics_df, "supplement_metrics.csv")
    if len(preds_df):
        ex.table(preds_df, "supplement_predictions.csv")
        preds_df.to_parquet(ex.dir / "supplement_predictions.parquet", index=False)

    # Reproduction check: refit HGB vs frozen HGB row predictions.
    repro = {}
    if FROZEN_PREDS.exists() and len(preds_df):
        frozen = pd.read_csv(FROZEN_PREDS)
        hgb = preds_df[preds_df.model == "hgb"]
        keys = ["feature_tier", "split", "target", "circuit_id",
                "physical_error_rate", "logical_error_budget", "factory_id"]
        merged = frozen.merge(hgb, on=keys, suffixes=("_frozen", "_refit"))
        if len(merged):
            rel = np.abs(merged.y_pred_refit - merged.y_pred_frozen) / \
                np.maximum(merged.y_pred_frozen, 1e-9)
            rho = spearmanr(merged.y_pred_frozen, merged.y_pred_refit).statistic
            repro = {"n_compared": int(len(merged)),
                     "max_abs_rel_diff": float(np.nanmax(rel)),
                     "median_abs_rel_diff": float(np.nanmedian(rel)),
                     "prediction_spearman": float(rho)}
            ex.log(f"reproduction HGB: {len(merged)} rows, "
                   f"max rel diff {repro['max_abs_rel_diff']:.3e}, "
                   f"rho {repro['prediction_spearman']:.6f}")

    ex.save_metrics(
        models=available_models(),
        n_label_rows=int(len(labels)),
        n_feasible_rows=int(len(ok)),
        n_circuits=int(ok.circuit_id.nunique()),
        n_prediction_rows=int(len(preds_df)),
        reproduction_hgb=repro,
        caveat=("GPU supplement to the frozen EXP-05 physical-layer run. The "
                "partition, feasible set and circuit subsampling (seed 42) "
                "reproduce EXP-05; ridge/rf/hgb are refit on that partition, "
                "xgb and mlp_gpu are new back-ends. runtime_seconds remains the "
                "analytic proxy label, not a measured hardware runtime."),
    )
    ex.finalize()

    print("\n=== EXP-05 SUPPLEMENT MdALEclip ===")
    if len(metrics_df):
        print(metrics_df.pivot_table(index=["feature_tier", "split", "target"],
                                     columns="model",
                                     values="mdale_clipped").round(4).to_string())
    if repro:
        print("\nreproduction:", repro)


if __name__ == "__main__":
    main()
