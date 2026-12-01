"""EXP-07: feature leakage audit, ablation and permutation importance (P1-2).

Three views on whether the raw22 synthesis-free descriptors leak the T-count
label:

  1. Marginals: Spearman correlation of every descriptor with the label,
     overall and per source, plus per-family correlations for families with
     >=30 circuits.
  2. Leave-one-feature-group-out refits on the frozen cross-source protocol
     (train MQT_Bench, test QCircuitBench): dropping a genuinely informative
     group should degrade accuracy; dropping a leaked group should not rescue
     cross-source error on its own.
  3. Permutation importance: on the held-out cross-source test set, permute
     each feature column (5 repeats) and record the rise in MdALE-clipped.

The six post-decomposition descriptors are reported separately as the
decomposition-aware upper-bound tier; they are never mixed into the raw22
ablation.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import (CONFIG_FEATURES, EXTERNAL_SOURCE, Experiment,
                        POST_DECOMP_FEATURES, RAW_FEATURES, exp_id,
                        get_feature_columns, load_config, load_v1, merge_v1, v1_inputs)
from src import metrics as M
from src.models import available_models, fit_predict, to_resource_space

COARSE_RE = re.compile(r"_n\d+$")

FEATURE_GROUPS = {
    "gate_counts": ["gate_count", "one_qubit_gates", "two_qubit_gates",
                    "multi_qubit_gates", "cx_count"],
    "rotation_counts": ["t_count_orig", "tdg_count_orig", "ccx_count_orig",
                         "rz_count_orig"],
    "structure_graph": ["num_qubits", "circuit_depth", "distinct_gate_types",
                        "gate_type_entropy", "gate_density", "gates_per_layer",
                        "depth_per_qubit", "interaction_edges", "degree_mean",
                        "degree_max", "graph_density", "connected_components",
                        "largest_component"],
    "post_decomposition": list(POST_DECOMP_FEATURES),
    "config": list(CONFIG_FEATURES),
}
PERMUTE_REPEATS = 5
# Permutation importance below stays HGB-only; the ablation refit loop covers
# every backend available in the current environment.
MODELS = [m for m in ["hgb", "rf", "xgb", "mlp_gpu"]
          if m in available_models()]
TARGET = "logical_t_count"


def crosssrc_split(df: pd.DataFrame):
    src = df[df.source != EXTERNAL_SOURCE]
    te = df[df.source == EXTERNAL_SOURCE]
    return src, te


def correlation_table(df: pd.DataFrame) -> pd.DataFrame:
    pos = df[df[TARGET] > 0]
    y = np.log1p(pos[TARGET].to_numpy(dtype=float))
    rows = []
    for feat in RAW_FEATURES + POST_DECOMP_FEATURES:
        if feat not in pos.columns:
            continue
        x = pos[feat].to_numpy(dtype=float)
        rho_all, p_all = spearmanr(x, y) if np.std(x) > 0 else (np.nan, np.nan)
        rec = {"feature": feat, "tier": "post_decomp" if feat in POST_DECOMP_FEATURES
               else "raw22", "spearman_overall": float(rho_all),
               "p_overall": float(p_all) if np.isfinite(p_all) else np.nan}
        for src_name, sub in pos.groupby("source"):
            xs = sub[feat].to_numpy(dtype=float)
            ys = np.log1p(sub[TARGET].to_numpy(dtype=float))
            rho, _ = spearmanr(xs, ys) if np.std(xs) > 0 else (np.nan, np.nan)
            rec[f"spearman_{src_name}"] = float(rho)
        rows.append(rec)
    # per-family strongest correlations (families with >=30 positive rows)
    fam_rows = []
    pos = pos.copy()
    pos["family_coarse"] = pos.algorithm.map(lambda a: COARSE_RE.sub("", str(a)))
    for fam, g in pos.groupby("family_coarse"):
        if len(g) < 30:
            continue
        ys = np.log1p(g[TARGET].to_numpy(dtype=float))
        for feat in RAW_FEATURES:
            if feat not in g.columns:
                continue
            xs = g[feat].to_numpy(dtype=float)
            if np.std(xs) == 0:
                continue
            rho, _ = spearmanr(xs, ys)
            fam_rows.append({"family_coarse": fam, "feature": feat,
                             "spearman": float(rho), "n": len(g)})
    return pd.DataFrame(rows), pd.DataFrame(fam_rows)


def ablation(src: pd.DataFrame, te: pd.DataFrame, ex: Experiment) -> pd.DataFrame:
    base_cols = get_feature_columns("raw22", src)
    y_tr = src[TARGET].to_numpy(dtype=float)
    y_te = te[TARGET].to_numpy(dtype=float)
    rows = []

    def fit_eval(cols, model, label):
        res = fit_predict(src[cols], y_tr, te[cols], model, seed=0)
        yp = to_resource_space(res.y_pred_log, y_te)
        rec = {"model": model, "variant": label, "n_features": len(cols),
               "fit_seconds": res.fit_seconds, "predict_seconds": res.predict_seconds}
        rec.update(M.all_metrics(y_te, yp))
        return rec, yp

    baseline_preds = {}
    for model in MODELS:
        try:
            rec, yp = fit_eval(base_cols, model, "raw22_baseline")
        except Exception as exc:
            ex.log(f"  SKIP baseline {model}: {type(exc).__name__}: {exc}")
            continue
        rows.append(rec)
        baseline_preds[model] = yp
        ex.log(f"baseline {model}: MdAPE={rec['mdape_pct']:.2f} "
               f"MdALEclip={rec['mdale_clipped']:.4f}")

    for group, feats in FEATURE_GROUPS.items():
        drop = [f for f in feats if f in base_cols]
        cols = [c for c in base_cols if c not in drop]
        if not cols:
            continue
        for model in MODELS:
            if model not in baseline_preds:
                continue
            try:
                rec, yp = fit_eval(cols, model, f"drop_{group}")
            except Exception as exc:
                ex.log(f"  SKIP drop {group} [{model}]: {type(exc).__name__}: {exc}")
                continue
            base = next(r for r in rows if r["model"] == model
                        and r["variant"] == "raw22_baseline")
            rec["delta_mdale_clipped_vs_baseline"] = (
                rec["mdale_clipped"] - base["mdale_clipped"])
            rec["dropped_features"] = ";".join(drop)
            rows.append(rec)
            ex.log(f"  drop {group} [{model}]: "
                   f"MdALEclip={rec['mdale_clipped']:.4f} "
                   f"Δ={rec['delta_mdale_clipped_vs_baseline']:+.4f}")
    return pd.DataFrame(rows)


def permutation_importance(te: pd.DataFrame, src: pd.DataFrame,
                           ex: Experiment) -> pd.DataFrame:
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    base_cols = get_feature_columns("raw22", src)
    y_tr = np.log1p(src[TARGET].to_numpy(dtype=float))
    y_te = te[TARGET].to_numpy(dtype=float)
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                           ("sc", StandardScaler())]), base_cols)],
        remainder="drop")
    pipe = Pipeline([("pre", pre),
                     ("est", HistGradientBoostingRegressor(
                         max_iter=400, max_depth=6, learning_rate=0.08,
                         l2_regularization=1.0, random_state=0))])
    pipe.fit(src[base_cols], y_tr)

    def _predict(X: pd.DataFrame) -> np.ndarray:
        pred = np.clip(pipe.predict(X), -50.0, 20.0)
        return to_resource_space(pred, y_te)

    yp_base = _predict(te[base_cols])
    base_err = M.mdale_clipped(y_te, yp_base)
    ex.log(f"permutation baseline MdALEclip={base_err:.4f}")
    rng = np.random.default_rng(42)
    rows = []
    for feat in base_cols:
        if feat not in te.columns:
            continue
        tier = ("configuration" if feat in CONFIG_FEATURES
                else "post_decomposition" if feat in POST_DECOMP_FEATURES
                else "structural")
        deltas = []
        for rep in range(PERMUTE_REPEATS):
            Xp = te[base_cols].copy()
            Xp[feat] = rng.permutation(Xp[feat].to_numpy())
            yp = _predict(Xp)
            deltas.append(M.mdale_clipped(y_te, yp) - base_err)
        rows.append({"feature": feat, "tier": tier,
                     "importance_mean": float(np.mean(deltas)),
                     "importance_sd": float(np.std(deltas)),
                     "repeats": PERMUTE_REPEATS,
                     "baseline_mdale_clipped": base_err})
        ex.log(f"  perm [{tier}] {feat}: Δ={np.mean(deltas):+.4f}")
    return pd.DataFrame(rows).sort_values("importance_mean", ascending=False)


def main():
    cfg = load_config("feature_audit.yaml") if (
        __import__("pathlib").Path(__file__).resolve().parents[1]
        / "configs" / "feature_audit.yaml").exists() else {}
    ex = Experiment(exp_id("EXP07", "feature_audit"),
                    {"config": cfg, "stage": "EXP-07"},
                    inputs=v1_inputs())
    ex.require_inputs()
    ex.log("EXP-07 start: leakage audit, ablation, permutation importance")
    feat, lab, ft, man = load_v1()
    df = merge_v1(feat, lab, ft)
    src, te = crosssrc_split(df)
    ex.log(f"crosssrc: source rows={len(src)} test rows={len(te)}")

    corr, fam_corr = correlation_table(df)
    ex.table(corr, "feature_correlation.csv")
    if len(fam_corr):
        ex.table(fam_corr, "per_family_correlation.csv")

    abl = ablation(src, te, ex)
    ex.table(abl, "ablation_table.csv")

    perm = permutation_importance(te, src, ex)
    ex.table(perm, "permutation_importance.csv")

    leaked = corr[(corr.tier == "raw22") &
                  (corr.spearman_overall.abs() >= 0.3)]
    ex.save_metrics(
        n_source_rows=int(len(src)), n_test_rows=int(len(te)),
        n_raw_features=len(RAW_FEATURES), n_post_features=len(POST_DECOMP_FEATURES),
        strong_marginal_correlations=leaked.to_dict("records"),
        ablation=abl.to_dict("records"),
        permutation_top=perm.head(10).to_dict("records"),
        note=("Marginal correlation alone cannot exclude multivariate "
              "leakage; ablation and permutation importance provide the "
              "multivariate checks. Post-decomposition features are an "
              "upper-bound tier and are not part of the raw22 ablation."))
    ex.finalize()
    print("\n=== ABLATION (MdALE-clipped, cross-source) ===")
    print(abl.pivot_table(index="variant", columns="model",
                          values="mdale_clipped").round(4).to_string())
    print("\n=== TOP PERMUTATION IMPORTANCE ===")
    print(perm.head(10).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
