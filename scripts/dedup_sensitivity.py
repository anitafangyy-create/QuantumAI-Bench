#!/usr/bin/env python3
"""Near-duplicate sensitivity analysis for protocol A (grouped split).

The released manifest contains duplicate qasm_sha256 values among MQT Bench
randomcircuit instances. A circuit-level GroupShuffleSplit can place two
structurally identical circuits on opposite sides of the split, which makes the
headline in-distribution error an interpolation estimate. This script quantifies
that effect with three otherwise identical settings:

  as_released   : group by circuit_id (the published protocol A)
  hash_grouped  : group by qasm_sha256, so an entire duplicate group stays on
                  one side of the split (leakage-safe split, no data removed)
  one_per_hash  : keep one representative circuit per qasm_sha256 group, then
                  split by circuit_id (leakage-free by removal)

Models, features, hyperparameters, targets and seeds are imported from
train_models.py so that the comparison differs only in the split definition.

Outputs:
  results/evaluation/dedup_sensitivity.csv   per (variant, model, seed) metrics
  results/evaluation/dedup_sensitivity.json  aggregated summary + leakage counts
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_models as tm  # noqa: E402

ROOT = HERE.parent
EVAL = ROOT / "results" / "evaluation"

TARGET = "logical_t_count"
SEEDS = [42, 123, 2026, 2027, 2028]
MODELS = ["rf", "xgb"]


def load_core() -> pd.DataFrame:
    df = tm.load_data()
    core = df[df["source"] != tm.EXTERNAL_SOURCE].copy()
    man = pd.read_parquet(ROOT / "raw_data" / "circuits_manifest.parquet")
    man = man[["circuit_id", "qasm_sha256"]].drop_duplicates("circuit_id")
    core = core.merge(man, on="circuit_id", how="left")
    core["hash_group"] = core["qasm_sha256"].fillna(core["circuit_id"])
    return core


def split_and_score(sub: pd.DataFrame, group_col: str, model: str, seed: int,
                    numeric: list[str], cat: list[str]) -> dict:
    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
    tr_idx, te_idx = next(gss.split(sub, groups=sub[group_col]))
    tr, te = sub.iloc[tr_idx], sub.iloc[te_idx]
    pipe = tm.make_model(model, numeric, cat)
    pipe.fit(tr[numeric + cat], np.log1p(tr[TARGET]))
    pred = pipe.predict(te[numeric + cat])
    m = tm.metrics(te[TARGET].to_numpy(dtype=float), pred)

    train_hashes = set(tr["hash_group"])
    test_dup_circuits = int(te.loc[te["hash_group"].isin(train_hashes), "circuit_id"].nunique())
    dup_groups = sub.groupby("hash_group")["circuit_id"].nunique()
    dup_groups = set(dup_groups[dup_groups > 1].index)
    m.update({
        "variant": None,  # filled by caller
        "model": model,
        "seed": seed,
        "n_train_rows": int(len(tr)),
        "n_test_rows": int(len(te)),
        "n_train_circuits": int(tr["circuit_id"].nunique()),
        "n_test_circuits": int(te["circuit_id"].nunique()),
        # circuits in the test side whose hash also occurs in the train side
        "n_test_circuits_with_train_hash": test_dup_circuits,
        "n_test_circuits_in_dup_group": int(
            te.loc[te["hash_group"].isin(dup_groups), "circuit_id"].nunique()),
    })
    return m


def main() -> None:
    core = load_core()
    numeric = [c for c in tm.STRUCT_FEATURES + tm.CONFIG_FEATURES if c in core.columns]
    cat = tm.CAT_FEATURES
    sub0 = core.dropna(subset=[TARGET]).copy()

    dup_counts = sub0.groupby("hash_group")["circuit_id"].nunique()
    dup_group_ids = set(dup_counts[dup_counts > 1].index)
    rep_ids = set(sub0.groupby("hash_group")["circuit_id"].first().tolist())
    dedup = sub0[sub0["circuit_id"].isin(rep_ids)].copy()

    variants = [
        ("as_released", sub0, "circuit_id"),
        ("hash_grouped", sub0, "hash_group"),
        ("one_per_hash", dedup, "circuit_id"),
    ]

    rows = []
    for variant, data, group_col in variants:
        for model in MODELS:
            for seed in SEEDS:
                m = split_and_score(data, group_col, model, seed, numeric, cat)
                m["variant"] = variant
                rows.append(m)
                print(f"  {variant:14s} {model:4s} seed={seed:<5d} "
                      f"MdAPE={m['mdape_pct']:.4f}%  "
                      f"leaked={m['n_test_circuits_with_train_hash']} circuits", flush=True)

    out = pd.DataFrame(rows)
    # Fixed precision keeps the scientific record byte-stable across reruns:
    # threaded tree ensembles can differ in the last floating-point bits.
    num_cols = out.select_dtypes(include="number").columns
    out[num_cols] = out[num_cols].round(6)
    out.to_csv(EVAL / "dedup_sensitivity.csv", index=False)

    agg = (out.groupby(["variant", "model"])
           .agg(mdape_mean_pct=("mdape_pct", "mean"),
                mdape_std_pct=("mdape_pct", "std"),
                r2_log_mean=("r2_log", "mean"),
                n_test_circuits=("n_test_circuits", "mean"),
                n_test_with_train_hash=("n_test_circuits_with_train_hash", "mean"))
           .round(6).reset_index())

    summary = {
        "design": {
            "target": TARGET,
            "models": MODELS,
            "seeds": SEEDS,
            "test_size": 0.3,
            "features": len(numeric),
            "source": "MQT Bench only (QCircuitBench excluded from protocols A-C)",
            "variants": [v[0] for v in variants],
        },
        "corpus": {
            "circuits": int(sub0["circuit_id"].nunique()),
            "rows": int(len(sub0)),
            "duplicate_hash_groups": len(dup_group_ids),
            "circuits_in_duplicate_groups": int(
                sub0.loc[sub0["hash_group"].isin(dup_group_ids), "circuit_id"].nunique()),
            "circuits_after_one_per_hash": int(dedup["circuit_id"].nunique()),
        },
        "aggregated": agg.to_dict("records"),
    }
    (EVAL / "dedup_sensitivity.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    print("\n=== aggregated MdAPE (%) ===")
    print(agg.to_string(index=False))
    print(f"\nwrote {EVAL / 'dedup_sensitivity.csv'}")
    print(f"wrote {EVAL / 'dedup_sensitivity.json'}")


if __name__ == "__main__":
    main()
