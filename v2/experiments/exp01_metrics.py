"""EXP-01: corrected metrics, four-protocol rerun, two-stage zero model,
circuit-level cluster bootstrap.

All V1 result files stay untouched; this module writes only into v2/results/.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import (EXTERNAL_SOURCE, Experiment, V2RES, exp_id,
                        get_feature_columns, load_config, load_v1, merge_v1,
                        v1_inputs)
from src import metrics as M
from src.models import fit_predict, to_resource_space

TARGETS = ["logical_t_count", "physical_qubits"]
LOSO_TARGETS = ["logical_t_count"]
SEEDS = [42, 123, 2026, 2027, 2028]


def _feature_cols(df: pd.DataFrame, tier: str = "full") -> list[str]:
    alias = "full28" if tier in ("full", "full28") else "raw22"
    return get_feature_columns(alias, df)


def protocol_splits(df: pd.DataFrame, cfg: dict):
    """Yield (protocol, target, model-independent split frames, label)."""
    core = df[df["source"] != EXTERNAL_SOURCE]
    from sklearn.model_selection import GroupShuffleSplit
    for seed in SEEDS[: cfg.get("grouped_seeds", 5)]:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
        tr, te = next(gss.split(core, groups=core["circuit_id"]))
        yield "grouped", TARGETS, core.iloc[tr], core.iloc[te], {"seed": seed}
    algos = sorted(core.algorithm.unique())
    for algo in algos:
        te = core[core.algorithm == algo]
        tr = core[core.algorithm != algo]
        if len(te) < 20 or tr.circuit_id.nunique() < 10:
            continue
        yield "loso", LOSO_TARGETS, tr, te, {"heldout": algo}
    th = cfg.get("scale_threshold", 16)
    yield "scale", TARGETS, core[core.num_qubits <= th], core[core.num_qubits > th], {}
    yield "crosssrc", TARGETS, df[df.source != EXTERNAL_SOURCE], df[df.source == EXTERNAL_SOURCE], {}


def run_predictions(df: pd.DataFrame, cfg: dict, ex: Experiment):
    models = cfg.get("models", ["ridge", "rf", "hgb", "xgb", "mlp_gpu"])
    tier = cfg.get("feature_tier", "full")
    feats = _feature_cols(df, tier)
    chunks = []
    n_fit = 0
    t0 = time.time()
    for protocol, targets, tr, te, meta in protocol_splits(df, cfg):
        for target in targets:
            cols = [c for c in feats if not (target == "logical_qubits" and c == "num_qubits")]
            ytr = tr[target].to_numpy(dtype=float)
            yte = te[target].to_numpy(dtype=float)
            for model in models:
                try:
                    r = fit_predict(tr[cols], ytr, te[cols], model, seed=0)
                except Exception as exc:
                    ex.log(f"  SKIP {protocol}/{target}/{model}: {type(exc).__name__}: {exc}")
                    continue
                pred = to_resource_space(r.y_pred_log, yte)
                chunk = pd.DataFrame({
                    "protocol": protocol, "target": target, "model": model,
                    "circuit_id": te.circuit_id.to_numpy(),
                    "algorithm": te.algorithm.to_numpy(),
                    "source": te.source.to_numpy(),
                    "y_true": yte, "y_pred": pred,
                    "seed": meta.get("seed", -1), "heldout": meta.get("heldout", ""),
                    "fit_seconds": r.fit_seconds, "predict_seconds": r.predict_seconds,
                    "device": r.device,
                })
                chunks.append(chunk)
                n_fit += 1
                if n_fit % 20 == 0:
                    ex.log(f"  {n_fit} fits done ({time.time()-t0:.0f}s)")
    out = pd.concat(chunks, ignore_index=True)
    ex.log(f"predictions: {len(out)} rows from {n_fit} fits in {time.time()-t0:.0f}s")
    return out


def metrics_table(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (p, t, m), g in pred.groupby(["protocol", "target", "model"]):
        if p == "loso":
            # LOSO is reported per fold; aggregate as the median over folds,
            # matching the V1 headline convention.
            keys = ["mdape_pct", "mdale", "mdale_clipped", "mdale_eps",
                    "f10_rate", "u10_rate", "zero_prediction_rate",
                    "positive_target_coverage"]
            per_fold = []
            for _, fold in g.groupby("heldout"):
                per_fold.append(M.all_metrics(fold.y_true.to_numpy(),
                                              fold.y_pred.to_numpy()))
            agg = pd.DataFrame(per_fold)[keys].median()
            rec = {"protocol": p, "target": t, "model": m,
                   "n_samples": int(len(g)), "n_folds": int(g.heldout.nunique()),
                   "n_zero": int((g.y_true == 0).sum())}
            rec.update({k: float(v) for k, v in agg.items()})
            rows.append(rec)
        else:
            rec = {"protocol": p, "target": t, "model": m,
                   "n_samples": int(len(g)), "n_folds": 1,
                   "n_zero": int((g.y_true == 0).sum())}
            rec.update(M.all_metrics(g.y_true.to_numpy(), g.y_pred.to_numpy()))
            rows.append(rec)
    return pd.DataFrame(rows)


def _oof_zero_probability(Xtr: pd.DataFrame, is_zero: np.ndarray, groups: np.ndarray,
                          seed: int = 0) -> np.ndarray:
    gkf = GroupKFold(n_splits=5)
    prob = np.zeros(len(Xtr))
    for a, b in gkf.split(Xtr, is_zero, groups=groups):
        clf = Pipeline([("imp", SimpleImputer(strategy="median")),
                        ("sc", StandardScaler()),
                        ("est", HistGradientBoostingClassifier(max_iter=200,
                                                               max_depth=5,
                                                               random_state=seed))])
        clf.fit(Xtr.iloc[a], is_zero[a])
        prob[b] = clf.predict_proba(Xtr.iloc[b])[:, 1]
    return prob


def two_stage(pred: pd.DataFrame, df: pd.DataFrame, cfg: dict, ex: Experiment):
    """Compare direct log1p regression against an explicit zero/non-zero gate.

    The decision threshold is selected by 5-fold GroupKFold on the TRAINING
    split only; the test split never participates in threshold selection.
    """
    tier = cfg.get("feature_tier", "full")
    cols = _feature_cols(df, tier)
    rows, pred_chunks, thresholds = [], [], {}
    for protocol, targets, tr, te, meta in protocol_splits(df, cfg):
        if protocol == "loso":
            continue  # 32 folds x threshold search is disproportionate here
        for target in targets:
            if target != "logical_t_count":
                continue
            is_zero_tr = (tr[target].to_numpy() == 0).astype(int)
            is_zero_te = (te[target].to_numpy() == 0).astype(int)
            if is_zero_tr.sum() < 10 or is_zero_tr.sum() == len(is_zero_tr):
                continue
            key = f"{protocol}_{meta.get('seed', -1)}"
            oof = _oof_zero_probability(tr[cols], is_zero_tr,
                                        tr.circuit_id.to_numpy())
            grid = np.linspace(0.05, 0.95, 19)
            f1s = []
            for tau in grid:
                pz = (oof >= tau).astype(int)
                tp = int(np.sum((is_zero_tr == 1) & (pz == 1)))
                fp = int(np.sum((is_zero_tr == 0) & (pz == 1)))
                fn = int(np.sum((is_zero_tr == 1) & (pz == 0)))
                f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
            tau = float(grid[int(np.argmax(f1s))])
            thresholds[key] = tau
            clf = Pipeline([("imp", SimpleImputer(strategy="median")),
                            ("sc", StandardScaler()),
                            ("est", HistGradientBoostingClassifier(max_iter=200,
                                                                   max_depth=5,
                                                                   random_state=0))])
            clf.fit(tr[cols], is_zero_tr)
            prob_te = clf.predict_proba(te[cols])[:, 1]
            # positive-only regressor, trained on strictly positive training rows
            pos = tr[target].to_numpy() > 0
            reg = HistGradientBoostingRegressor(max_iter=400, max_depth=6,
                                                learning_rate=0.08,
                                                l2_regularization=1.0,
                                                random_state=0)
            reg.fit(tr.loc[pos, cols], np.log1p(tr.loc[pos, target].to_numpy()))
            y_hat = np.zeros(len(te))
            nz = prob_te < tau
            if nz.any():
                y_hat[nz] = to_resource_space(
                    np.clip(reg.predict(te.loc[nz, cols]), -50, 20),
                    te[target].to_numpy())
            # Recompute the direct hgb baseline in this exact split so the
            # row order is guaranteed identical (df carries 27 config rows
            # per circuit; sorting would silently misalign predictions).
            _r = fit_predict(tr[cols], tr[target].to_numpy(dtype=float),
                             te[cols], "hgb", seed=0)
            y_direct = to_resource_space(_r.y_pred_log, te[target].to_numpy())
            for label, yp in [("direct_log1p_hgb", y_direct), ("two_stage", y_hat)]:
                if not np.all(np.isfinite(yp)):
                    continue
                rec = {"protocol": protocol, "target": target, "strategy": label,
                       "seed": meta.get("seed", -1), "threshold_tau": tau}
                rec.update(M.all_metrics(te[target].to_numpy(), yp))
                rows.append(rec)
                if label == "two_stage":
                    pred_chunks.append(pd.DataFrame({
                        "protocol": protocol, "target": target, "strategy": label,
                        "circuit_id": te.circuit_id.to_numpy(),
                        "y_true": te[target].to_numpy(), "y_pred": yp,
                        "zero_probability": prob_te, "threshold_tau": tau}))
    return pd.DataFrame(rows), pd.concat(pred_chunks, ignore_index=True) if pred_chunks else pd.DataFrame(), thresholds


def fast_cluster_bootstrap(g: pd.DataFrame, metric: str, n_boot: int, seed: int):
    """Bootstrap a median-of-per-row-errors statistic by circuit clusters.

    Per-row errors are fixed for a fitted model, so each bootstrap replicate is
    just a re-weighting of those errors; circuits drawn k times contribute k
    separate clusters (never de-duplicated after concatenation).
    """
    y = g.y_true.to_numpy(dtype=float)
    p = g.y_pred.to_numpy(dtype=float)
    if metric == "mdale":
        both = (y > 0) & (p > 0)
        err = np.abs(np.log10(p[both]) - np.log10(y[both]))
        keep = both
    elif metric == "mdape_pct":
        pos = y > 0
        err = 100.0 * np.abs(p[pos] - y[pos]) / y[pos]
        keep = pos
    elif metric == "mdale_clipped":
        pos = y > 0
        err = np.abs(np.log10(np.maximum(p[pos], 1.0))
                     - np.log10(np.maximum(y[pos], 1.0)))
        keep = pos
    elif metric == "f10_rate":
        pos = y > 0
        ratio = p[pos] / y[pos]
        err = ((ratio > 10) | (ratio < 0.1)).astype(float)
        keep = pos
    else:
        raise ValueError(metric)
    ids = g.circuit_id.to_numpy()[keep]
    groups: dict[object, np.ndarray] = {}
    for cid, idx in pd.Series(np.arange(len(err))).groupby(ids).groups.items():
        groups[cid] = err[np.asarray(idx, dtype=int)]
    keys = np.asarray(list(groups.keys()), dtype=object)
    rng = np.random.default_rng(seed)
    est = np.empty(n_boot)
    # Rates are means of 0/1 indicators, not medians of them.
    agg = np.mean if metric == "f10_rate" else np.median
    for i in range(n_boot):
        sampled = rng.choice(keys, size=len(keys), replace=True)
        est[i] = agg(np.concatenate([groups[c] for c in sampled]))
    return tuple(float(v) for v in np.percentile(est, [2.5, 50, 97.5]))


MODEL_ORDER = ["rf", "hgb", "xgb", "ridge", "mlp_gpu"]
MODEL_LABEL = {"rf": "RF", "hgb": "HGB", "xgb": "XGB", "ridge": "Ridge",
               "mlp_gpu": "MLP"}
MODEL_COLOR = {"rf": "#4C78A8", "hgb": "#54A24B", "xgb": "#72B7B2",
               "ridge": "#E45756", "mlp_gpu": "#B279A2"}


def figures(metrics_df: pd.DataFrame, zero_df: pd.DataFrame, ex: Experiment):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = metrics_df[(metrics_df.target == "logical_t_count") &
                   (metrics_df.protocol == "crosssrc")]
    m = m.set_index("model").reindex(MODEL_ORDER).dropna(subset=["mdape_pct"])
    labels = [MODEL_LABEL.get(i, i) for i in m.index]
    colors = [MODEL_COLOR.get(i, "#999999") for i in m.index]
    x = np.arange(len(m))

    panels = [
        ("mdape_pct", "MdAPE (%)", True),
        ("mdale_clipped", "MdALE-clip (dex)", False),
        ("f10_rate", "$F_{10}$ rate", False),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=False)
    for ax, (col, ylabel, log_scale) in zip(axes, panels):
        ax.bar(x, m[col], color=colors, width=0.62)
        if log_scale:
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, max(1.0, float(m[col].max()) * 1.15))
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Cross-source T-count, by metric definition", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(ex.dir / "metric_comparison.png", dpi=200)
    plt.close(fig)

    if len(zero_df):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
        for ax, (strategy, g) in zip(axes, zero_df.groupby("strategy")):
            vals = [g.zero_tp.mean(), g.zero_fp.mean(), g.zero_fn.mean()]
            ax.bar(["TP", "FP", "FN"], vals, color=["#2a7", "#d75", "#a55"])
            ax.set_title(f"{strategy}\nzero-class confusion (mean over splits)", fontsize=9)
            ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(ex.dir / "zero_class_confusion_matrices.png", dpi=200)
        plt.close(fig)


def main():
    cfg = {**load_config("metrics.yaml"), **load_config("models.yaml")}
    ex = Experiment(exp_id("EXP01", "metric_audit"), {"config": cfg, "stage": "EXP-01"},
                    inputs=v1_inputs())
    ex.require_inputs()
    ex.log("EXP-01 start (V2 metrics, full four-protocol rerun)")
    feat, lab, ft, man = load_v1()
    df = merge_v1(feat, lab, ft)
    ex.log(f"merged feasible rows={len(df)} circuits={df.circuit_id.nunique()}")

    pred = run_predictions(df, cfg, ex)
    pred.to_parquet(ex.dir / "predictions_all.parquet", index=False)
    key = pred[(pred.protocol == "crosssrc") & (pred.target == "logical_t_count")]
    ex.table(key, "predictions_original.csv")
    ex.log(f"predictions_original.csv: {len(key)} rows (crosssrc / T-count)")

    mt = metrics_table(pred)
    ex.table(mt, "metrics_by_protocol.csv")
    ex.log(f"metrics_by_protocol.csv: {len(mt)} rows")

    zero_df, two_pred, thresholds = two_stage(pred, df, cfg, ex)
    ex.table(zero_df, "zero_class_metrics.csv")
    if len(two_pred):
        ex.table(two_pred, "predictions_two_stage.csv")
    ex.log(f"two-stage threshold taus: {thresholds}")

    n_boot = int(cfg.get("n_boot", 2000))
    boot_rows = []
    cs = pred[(pred.protocol == "crosssrc") & (pred.target == "logical_t_count")]
    for model in sorted(cs.model.unique()):
        g = cs[cs.model == model]
        for metric in ("mdale", "mdale_clipped", "mdape_pct", "f10_rate"):
            lo, med, hi = fast_cluster_bootstrap(g, metric, n_boot, seed=42)
            boot_rows.append({"protocol": "crosssrc", "model": model, "metric": metric,
                              "n_boot": n_boot, "cluster": "circuit_id",
                              "estimate": med, "ci_lower": lo, "ci_upper": hi})
        ex.log(f"  bootstrap done: {model}")
    ex.table(pd.DataFrame(boot_rows), "bootstrap_ci.csv")

    figures(mt, zero_df, ex)

    cross = mt[(mt.protocol == "crosssrc") & (mt.target == "logical_t_count")]
    ex.save_metrics(
        stage="EXP-01", n_predictions=int(len(pred)), n_fits=int(mt.shape[0]),
        metric_definitions={
            "mdape": "100*median(|pred-true|/true) over true>0",
            "mdale": "median(|log10(pred)-log10(true)|) over true>0 & pred>0 (subset-dependent)",
            "mdale_clipped": "same as mdale but predictions are floored at 1 so every "
                             "positive-target row stays in the denominator",
            "f10": "fraction with pred/true>10 or <0.1 over true>0",
            "note": "V1 column 'mdape_pct' was 100*median(|log10(pred/true)|), "
                    "a log-ratio, not a percentage error"},
        cross_source=cross[["model", "mdape_pct", "mdale", "mdale_clipped",
                            "f10_rate"]].to_dict("records"),
        two_stage=zero_df.groupby("strategy")[["zero_f1", "zero_precision", "zero_recall",
                                               "mdale", "mdape_pct"]].mean().to_dict("index"),
        bootstrap=boot_rows, thresholds=thresholds)
    ex.finalize()
    print("\n=== CROSS-SOURCE T-COUNT (V2 METRICS) ===")
    print(cross[["model", "mdape_pct", "mdale", "mdale_clipped", "f10_rate",
                 "zero_prediction_rate", "positive_target_coverage"]].round(4).to_string(index=False))
    print("\n=== TWO-STAGE ZERO MODEL ===")
    if len(zero_df):
        print(zero_df.groupby("strategy")[["zero_precision", "zero_recall", "zero_f1",
                                           "mdale", "mdape_pct", "f10_rate"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
