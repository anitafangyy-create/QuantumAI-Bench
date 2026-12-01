"""EXP-05: physical-resource sensitivity and prediction uncertainty.

The frozen V1 27-point grid (3 eps x 3 p x 3 budget, 15-patch factory) is
never overwritten. A separate sensitivity grid is generated here with
expanded p / error-budget axes and two explicitly documented factory
parameterisations. Physical-layer models take the configuration variables
as inputs; they are not reused from the fixed-config model.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import (CONFIG_FEATURES, Experiment,
                        exp_id, feature_tier_columns, load_config, load_v1,
                        v1_inputs)
from src import metrics as M
from src.models import fit_predict, to_resource_space

P_TH, PREFACTOR, CYCLE_TIME = 1e-2, 0.03, 1e-6
D_VALUES = np.arange(3, 42, 2)
P_GRID = [1e-4, 2.5e-4, 5e-4, 1e-3, 2e-3]
BUDGET_GRID = [1e-2, 1e-3, 1e-6, 1e-9, 1e-12]
FACTORIES = {
    "baseline_15_patch": 15,
    "alternative_8_patch": 8,
}
# MdALE-clipped needs a target-scale-aware floor. physical_qubits is an
# integer count (floor 1); runtime_seconds is O(1e-6..1e-3) s, where a floor
# of 1 would clip BOTH truth and prediction to 1 and report a spurious zero.
CLIP_FLOOR = {"physical_qubits": 1.0, "runtime_seconds": 1e-9}
FACTORY_ASSUMPTIONS = {
    "baseline_15_patch": {"patch_count": 15,
                          "resource_formula": "2*d^2*(logical_qubits + n_factories*15)",
                          "assumption_source": "V1 qec_resources.py, 15-to-1 distillation"},
    "alternative_8_patch": {"patch_count": 8,
                            "resource_formula": "2*d^2*(logical_qubits + n_factories*8)",
                            "assumption_source": "parametric lower-overhead factory variant; "
                                                 "NOT a published factory, sensitivity axis only"},
}


def choose_distance_vectorised(p: np.ndarray, budget: np.ndarray,
                               rounds: np.ndarray):
    """Return the smallest odd code distance meeting the error budget."""
    out_d = np.full(len(p), np.nan)
    for d in D_VALUES:
        p_l = PREFACTOR * (p / P_TH) ** ((d + 1) / 2)
        p_total = 1.0 - (1.0 - p_l) ** np.maximum(rounds, 1)
        take = np.isnan(out_d) & (p_total <= budget)
        out_d[take] = d
        if not np.isnan(out_d).any():
            break
    return out_d


def build_sensitivity_labels(lab, feat, ex, cfg):
    f = feat.set_index("circuit_id")
    base = lab.merge(f[["circuit_depth"]].reset_index(), on="circuit_id", how="inner")
    base = base.rename(columns={"circuit_depth": "clifford_depth"})
    rows = []
    t0 = time.time()
    for fid, patches in FACTORIES.items():
        for p in P_GRID:
            for b in BUDGET_GRID:
                n = len(base)
                rounds = (base.logical_t_depth.to_numpy(dtype=float)
                          + base.clifford_depth.to_numpy(dtype=float))
                p_arr = np.full(n, p)
                b_arr = np.full(n, b)
                d = choose_distance_vectorised(p_arr, b_arr, rounds)
                feas = np.isfinite(d)
                t = base.logical_t_count.to_numpy(dtype=float)
                nq = base.num_qubits.to_numpy(dtype=float)
                n_fact = np.where(t > 0, np.ceil(t / np.maximum(rounds, 1)), 0)
                phys = np.where(feas, 2 * d ** 2 * (nq + n_fact * patches), np.nan)
                run = np.where(feas, rounds * d * CYCLE_TIME, np.nan)
                rows.append(pd.DataFrame({
                    "circuit_id": base.circuit_id.to_numpy(),
                    "algorithm": base.algorithm.to_numpy(),
                    "source": base.source.to_numpy(),
                    "synthesis_epsilon": base.synthesis_epsilon.to_numpy(),
                    "physical_error_rate": p, "logical_error_budget": b,
                    "factory_id": fid, "factory_patches": patches,
                    "code_distance": d, "rounds_total": rounds,
                    "physical_qubits": phys, "runtime_seconds": run,
                    "status": np.where(feas, "feasible", "infeasible_budget"),
                }))
    out = pd.concat(rows, ignore_index=True)
    ex.log(f"sensitivity labels: {len(out)} rows, {out.status.eq('feasible').sum()} feasible "
           f"({time.time()-t0:.0f}s)")
    return out


def physical_consistency(labels, ex):
    """Check the label model obeys its own monotonicity laws."""
    ok = labels[labels.status == "feasible"]
    checks = []
    key = ["circuit_id", "synthesis_epsilon", "factory_id"]
    # tighter budget -> distance must not decrease
    sub = ok[ok.physical_error_rate == 1e-3]
    piv = sub.pivot_table(index=key, columns="logical_error_budget",
                          values="code_distance", aggfunc="first")
    cols = sorted(piv.columns, reverse=True)  # loose -> tight
    diffs = np.diff(piv[cols].to_numpy(dtype=float), axis=1)
    checks.append({"check": "tighter_budget_never_lowers_code_distance",
                   "n_groups": int(len(piv)),
                   "violations": int(np.nansum(diffs < 0)),
                   "total_comparisons": int(np.isfinite(diffs).sum())})
    # higher physical error rate -> physical qubits must not decrease
    sub = ok[ok.logical_error_budget == 1e-6]
    piv = sub.pivot_table(index=key, columns="physical_error_rate",
                          values="physical_qubits", aggfunc="first")
    diffs = np.diff(piv[sorted(piv.columns)].to_numpy(dtype=float), axis=1)
    checks.append({"check": "higher_p_never_lowers_physical_qubits",
                   "n_groups": int(len(piv)),
                   "violations": int(np.nansum(diffs < 0)),
                   "total_comparisons": int(np.isfinite(diffs).sum())})
    # larger factory must not lower physical qubits
    sub = ok[(ok.physical_error_rate == 1e-3) & (ok.logical_error_budget == 1e-6)]
    piv = sub.pivot_table(index=["circuit_id", "synthesis_epsilon"],
                          columns="factory_patches", values="physical_qubits",
                          aggfunc="first")
    if 8 in piv.columns and 15 in piv.columns:
        diff = piv[15].to_numpy() - piv[8].to_numpy()
        checks.append({"check": "larger_factory_never_lowers_physical_qubits",
                       "n_groups": int(len(piv)),
                       "violations": int(np.nansum(diff < 0)),
                       "total_comparisons": int(np.isfinite(diff).sum())})
    checks.append({"check": "runtime_equals_rounds_times_d_times_cycle",
                   "n_groups": int(len(ok)),
                   "violations": int((np.abs(ok.runtime_seconds -
                                            ok.rounds_total * ok.code_distance * CYCLE_TIME)
                                      > 1e-9).sum()),
                   "total_comparisons": int(len(ok))})
    df = pd.DataFrame(checks)
    ex.table(df, "physical_consistency.csv")
    return df


def train_physical(labels, feat, cfg, ex, tier_name="full28"):
    """Fit physical-layer models for one descriptor tier.

    ``full28`` contains post-decomposition descriptors that encode much of
    the resource label; ``raw22`` is the synthesis-free, honest setting.
    """
    ok = labels[labels.status == "feasible"].copy()
    ok["log_p"] = np.log10(ok.physical_error_rate)
    ok["log_budget"] = np.log10(ok.logical_error_budget)
    ok["log_epsilon"] = np.log10(ok.synthesis_epsilon)
    cols = [c for c in feature_tier_columns(tier_name, with_config=False)
            if c in feat.columns]
    ok = ok.merge(feat[["circuit_id"] + cols].drop_duplicates("circuit_id"),
                  on="circuit_id", how="inner")
    Xcols = cols + CONFIG_FEATURES + ["factory_patches"]
    models = cfg.get("models", ["ridge", "rf", "hgb"])
    # Optional circuit-level subsampling keeps the 1.1M-row grid tractable;
    # sampling is by circuit_id so all its configurations stay together.
    max_rows = int(cfg.get("max_train_rows", 0))
    if max_rows and len(ok) > max_rows:
        rng = np.random.default_rng(42)
        ids = ok.circuit_id.unique()
        keep = set(rng.choice(ids, size=max(1, int(len(ids) * max_rows / len(ok))),
                              replace=False))
        ok = ok[ok.circuit_id.isin(keep)].copy()
        ex.log(f"subsampled to {len(ok)} rows / {len(keep)} circuits")
    rows, preds = [], []
    # (i) circuit-level grouped split
    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
    tr_i, te_i = next(gss.split(ok, groups=ok.circuit_id))
    splits = {"grouped_by_circuit": (ok.iloc[tr_i], ok.iloc[te_i])}
    # (ii) configuration holdout: p=2e-3 and budget=1e-2 never seen in training
    hold = (ok.physical_error_rate == 2e-3) | (ok.logical_error_budget == 1e-2)
    splits["heldout_config_extremes"] = (ok[~hold], ok[hold])
    for split_name, (tr, te) in splits.items():
        for target in ["physical_qubits", "runtime_seconds"]:
            for model in models:
                try:
                    r = fit_predict(tr[Xcols], tr[target].to_numpy(dtype=float),
                                    te[Xcols], model, seed=0)
                except Exception as exc:
                    ex.log(f"  SKIP {split_name}/{target}/{model}: {exc}")
                    continue
                yp = to_resource_space(r.y_pred_log, te[target].to_numpy(dtype=float))
                rec = {"feature_tier": tier_name, "split": split_name,
                       "target": target, "model": model,
                       "n_train": int(len(tr)), "n_test": int(len(te))}
                rec.update(M.all_metrics(te[target].to_numpy(dtype=float), yp,
                                        clipped_floor=CLIP_FLOOR[target]))
                # ranking stability within each configuration
                tmp = pd.DataFrame({"cfg": (te.physical_error_rate.astype(str) + "_"
                                            + te.logical_error_budget.astype(str) + "_"
                                            + te.factory_id.astype(str)),
                                    "y": te[target].to_numpy(dtype=float), "p": yp})
                sp = [spearmanr(g.y, g.p).statistic for _, g in tmp.groupby("cfg") if len(g) > 5]
                kt = [kendalltau(g.y, g.p).statistic for _, g in tmp.groupby("cfg") if len(g) > 5]
                rec["spearman_mean"] = float(np.nanmean(sp)) if sp else None
                rec["kendall_tau_mean"] = float(np.nanmean(kt)) if kt else None
                rec["worst_relative_underestimate_pct"] = float(np.max(
                    np.maximum(0, (tmp.y - tmp.p) / np.maximum(tmp.y, 1e-9)) * 100))
                rows.append(rec)
                if model == "hgb":
                    preds.append(pd.DataFrame({
                        "feature_tier": tier_name,
                        "split": split_name, "target": target, "model": model,
                        "circuit_id": te.circuit_id.to_numpy(),
                        "physical_error_rate": te.physical_error_rate.to_numpy(),
                        "logical_error_budget": te.logical_error_budget.to_numpy(),
                        "factory_id": te.factory_id.to_numpy(),
                        "y_true": te[target].to_numpy(dtype=float), "y_pred": yp}))
                ex.log(f"  {tier_name}/{split_name}/{target}/{model}: "
                       f"MdALE={rec['mdale']:.4f} "
                       f"clipped(floor={CLIP_FLOOR[target]:g})="
                       f"{rec['mdale_clipped']:.4f}")
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()


def figures(metrics_df, labels, ex):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ok = labels[labels.status == "feasible"]
    hm = ok.pivot_table(index="logical_error_budget", columns="physical_error_rate",
                        values="physical_qubits", aggfunc="median")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    for ax, (fid, g) in zip(axes, ok.groupby("factory_id")):
        p = g.pivot_table(index="logical_error_budget", columns="physical_error_rate",
                          values="physical_qubits", aggfunc="median")
        im = ax.imshow(np.log10(p.to_numpy(dtype=float)), aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(p.columns)))
        ax.set_xticklabels([f"{v:g}" for v in p.columns], rotation=45, fontsize=7)
        ax.set_yticks(range(len(p.index)))
        ax.set_yticklabels([f"{v:g}" for v in p.index], fontsize=7)
        ax.set_xlabel("physical error rate")
        ax.set_ylabel("logical error budget")
        ax.set_title(f"{fid}\nlog10 median physical qubits", fontsize=8)
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(ex.dir / "sensitivity_heatmaps.png", dpi=200)
    plt.close(fig)

    if len(metrics_df):
        # Ranking stability is reported for the synthesis-free tier only; the
        # full tier's near-deterministic descriptor->label map would inflate it.
        d = (metrics_df[metrics_df.feature_tier == "raw22"]
             if "feature_tier" in metrics_df.columns else metrics_df)
        if not len(d):
            d = metrics_df
        p = d.pivot_table(index="split", columns=["target", "model"],
                          values="spearman_mean")
        fig, ax = plt.subplots(figsize=(7.4, 3.2))
        p.plot(kind="bar", ax=ax)
        ax.set_ylabel("mean within-config Spearman rho")
        ax.set_title("Resource ranking stability across physical configurations")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7, ncol=3)
        fig.tight_layout()
        fig.savefig(ex.dir / "resource_ranking_stability.png", dpi=200)
        plt.close(fig)


def main():
    cfg = load_config("physical_sensitivity.yaml")
    ex = Experiment(exp_id("EXP05", "sensitivity"), {"config": cfg, "stage": "EXP-05"},
                    inputs=v1_inputs())
    ex.require_inputs()
    ex.log("EXP-05 start: V1 27-point grid preserved; sensitivity grid generated separately")
    feat, lab, ft, man = load_v1()
    labels = build_sensitivity_labels(lab, feat, ex, cfg)
    labels.to_parquet(ex.dir / "sensitivity_labels.parquet", index=False)
    ex.table(pd.DataFrame([{"factory_id": k, **v} for k, v in FACTORY_ASSUMPTIONS.items()]),
             "factory_assumptions.csv")

    cons = physical_consistency(labels, ex)
    met_parts, pred_parts = [], []
    for tier_name in ("raw22", "full28"):
        m, p = train_physical(labels, feat, cfg, ex, tier_name)
        met_parts.append(m)
        if len(p):
            pred_parts.append(p)
    met = pd.concat(met_parts, ignore_index=True)
    preds = pd.concat(pred_parts, ignore_index=True) if pred_parts else pd.DataFrame()
    ex.table(met, "sensitivity_metrics.csv")
    if len(preds):
        ex.table(preds, "sensitivity_predictions.csv")
    fact_cmp = (labels[labels.status == "feasible"]
                .groupby(["factory_id", "physical_error_rate", "logical_error_budget"])
                .agg(median_physical_qubits=("physical_qubits", "median"),
                     median_code_distance=("code_distance", "median"),
                     n_rows=("physical_qubits", "size")).reset_index())
    ex.table(fact_cmp, "factory_comparison.csv")
    figures(met, labels, ex)

    ex.save_metrics(
        n_sensitivity_configs=int(len(labels[["physical_error_rate",
                                               "logical_error_budget", "factory_id"]].drop_duplicates())),
        n_label_rows=int(len(labels)),
        p_grid=P_GRID, budget_grid=BUDGET_GRID, factories=FACTORY_ASSUMPTIONS,
        model_applicability=("p=2e-3 is within the analytic model's p/p_th=0.2 regime; "
                             "the 8-patch factory is a parametric sensitivity variant, "
                             "not a published distillation protocol"),
        consistency=cons.to_dict("records"),
        feature_tiers=["raw22", "full28"],
        clip_floor={"physical_qubits": 1.0, "runtime_seconds": 1e-9,
                    "note": ("MdALE-clipped uses a target-scale-aware floor. "
                             "A floor of 1 on runtime_seconds (O(1e-6) s) would "
                             "clip truth and prediction alike and yield a "
                             "spurious zero error; earlier runs using the "
                             "default floor are superseded.")},
        analytic_label_note=("runtime_seconds = rounds_total * code_distance * "
                             "cycle_time is an analytic function of the physical "
                             "grid, not a measured hardware runtime. Near-zero "
                             "error on this target is a consistency check of an "
                             "analytic formula, not evidence of generalisation."),
        tier_note=("full28 includes six post-decomposition descriptors that "
                   "encode much of the resource label; near-zero error in that "
                   "tier is a sanity check, not generalisation evidence. "
                   "raw22 is the synthesis-free, honest setting."),
        worst_u10=met[["feature_tier", "split", "target", "model",
                       "u10_rate"]].to_dict("records")
        if len(met) else [],
    )
    ex.finalize()
    print("\n=== PHYSICAL MODEL CONSISTENCY ===")
    print(cons.to_string(index=False))
    print("\n=== PHYSICAL-LAYER PREDICTION (MdALE-clipped, unified denominator) ===")
    print("floor: physical_qubits=1, runtime_seconds=1e-9 (target-scale aware)")
    print("runtime_seconds is an analytic label, not a measured runtime;")
    print("near-zero error there is a consistency check, not generalisation.")
    if len(met):
        print(met.pivot_table(index=["feature_tier", "split", "target"],
                              columns="model", values="mdale_clipped").round(4).to_string())
        print("\n=== UNDERESTIMATION U10 (safety-critical) ===")
        print(met.pivot_table(index=["feature_tier", "split", "target"],
                              columns="model", values="u10_rate").round(4).to_string())


if __name__ == "__main__":
    main()
