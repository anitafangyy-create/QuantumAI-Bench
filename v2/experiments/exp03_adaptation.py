"""EXP-03: few-shot target-domain calibration, split by feature tier.

The QCircuitBench test set is frozen before any calibration sampling. Every
calibration draw is circuit-level and disjoint from the test circuits.
For tree ensembles there is no gradient fine-tuning: the strategies are
``zero_shot``, ``target_augmentation`` (source + up-weighted calibration,
retrained), ``mixed_source`` (plain concatenation, retrained) and
``target_only`` (calibration only, reference ceiling/lower bound).

Two feature tiers are run for every (seed, ratio, method, model):

  ``raw22``  22 descriptors computable from the raw circuit only.
  ``full28`` raw22 + 6 post-decomposition descriptors. The latter are
             derived from the Clifford+T decomposition and encode much of
             the target itself; near-zero error in this tier is a sanity
             check on the descriptor->label map, NOT evidence of transfer.
             Reporting both tiers is required to avoid mistaking an
             expensive-label proxy for generalisation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import (EXTERNAL_SOURCE, Experiment,
                        POST_DECOMP_FEATURES, RAW_FEATURES,
                        exp_id, get_feature_columns, load_config, load_v1,
                        merge_v1, v1_inputs)
from src import metrics as M
from src.models import fit_predict, to_resource_space

RATIOS = [0.0, 0.01, 0.05, 0.10, 0.20]
SEEDS = [11, 22, 33, 44, 55]
METHODS = ["zero_shot", "target_augmentation", "mixed_source", "target_only"]
TIERS = {
    "raw22": RAW_FEATURES,
    "full28": list(RAW_FEATURES) + list(POST_DECOMP_FEATURES),
}


def freeze_target(df: pd.DataFrame, seed: int = 2026):
    qcb = df[df.source == EXTERNAL_SOURCE].drop_duplicates("circuit_id")
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    pool_idx, test_idx = next(gss.split(qcb, groups=qcb.circuit_id))
    pool = set(qcb.iloc[pool_idx].circuit_id)
    test = set(qcb.iloc[test_idx].circuit_id)
    assert not (pool & test)
    return pool, test


def run(df: pd.DataFrame, cfg: dict, ex: Experiment):
    models = cfg.get("models", ["rf", "hgb", "xgb"])
    ratios = cfg.get("ratios", RATIOS)
    seeds = cfg.get("seeds", SEEDS)
    tier_names = cfg.get("feature_tiers", list(TIERS))
    pool, test = freeze_target(df)
    te = df[(df.source == EXTERNAL_SOURCE) & df.circuit_id.isin(test)]
    src = df[df.source != EXTERNAL_SOURCE]
    ex.log(f"frozen target test circuits={len(test)}, calibration pool={len(pool)}, "
           f"test rows={len(te)}, source rows={len(src)}")
    y_te = te.logical_t_count.to_numpy(dtype=float)
    rows, algo_rows = [], []
    for tier in tier_names:
        cols = get_feature_columns(tier, df)
        ex.log(f"feature tier {tier}: {len(cols)} columns")
        for seed in seeds:
            rng = np.random.default_rng(seed)
            pool_order = rng.permutation(sorted(pool))
            for r in ratios:
                n_cal = int(round(len(pool_order) * r))
                cal_ids = set(pool_order[:n_cal])
                cal = df[(df.source == EXTERNAL_SOURCE) & df.circuit_id.isin(cal_ids)]
                for method in METHODS:
                    if r == 0.0 and method != "zero_shot":
                        continue
                    for model in models:
                        if method == "zero_shot":
                            tr, w = src, None
                        elif method == "target_only":
                            if len(cal) < 50:
                                continue
                            tr, w = cal, None
                        elif method == "target_augmentation":
                            tr = pd.concat([src, cal], ignore_index=True)
                            w = np.ones(len(tr))
                            w[len(src):] = float(cfg.get("calibration_weight", 5.0))
                        else:  # mixed_source
                            tr, w = pd.concat([src, cal], ignore_index=True), None
                        try:
                            res = fit_predict(tr[cols], tr.logical_t_count.to_numpy(),
                                              te[cols], model, seed=0,
                                              sample_weight=w)
                            yp = to_resource_space(res.y_pred_log, y_te)
                            device, ft, pt = res.device, res.fit_seconds, res.predict_seconds
                        except Exception as exc:
                            ex.log(f"  SKIP {tier} seed={seed} r={r} {method}/{model}: {exc}")
                            continue
                        rec = {"feature_tier": tier, "seed": seed,
                               "calibration_ratio": r, "method": method,
                               "model": model, "n_source": len(src),
                               "n_calibration": len(cal), "n_test": len(te),
                               "n_cal_circuits": len(cal_ids),
                               "training_time": ft, "inference_time": pt,
                               "device": device}
                        rec.update(M.all_metrics(y_te, yp))
                        rows.append(rec)
                        tmp = pd.DataFrame({"algorithm": te.algorithm.to_numpy(),
                                            "y_true": y_te, "y_pred": yp})
                        for algo, g in tmp.groupby("algorithm"):
                            if len(g) >= 30:
                                algo_rows.append({"feature_tier": tier,
                                                  "seed": seed, "calibration_ratio": r,
                                                  "method": method, "model": model,
                                                  "algorithm": algo, "n": len(g),
                                                  "mdale": M.mdale(g.y_true, g.y_pred),
                                                  "mdale_clipped":
                                                      M.mdale_clipped(g.y_true, g.y_pred)})
                ex.log(f"  {tier} seed={seed} r={r:.2f} done")
    return pd.DataFrame(rows), pd.DataFrame(algo_rows)


def figures(res: pd.DataFrame, ex: Experiment):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not len(res):
        return
    for tier, d in res.groupby("feature_tier"):
        d = d[d.model == "hgb"] if "hgb" in d.model.unique() else d
        agg = d.groupby(["calibration_ratio", "method"]).mdale_clipped.agg(
            ["mean", "std"]).reset_index()
        fig, ax = plt.subplots(figsize=(7.4, 3.8))
        for method, g in agg.groupby("method"):
            ax.errorbar(g.calibration_ratio * 100, g["mean"], yerr=g["std"],
                        marker="o", capsize=3, label=method)
        ax.set_xlabel("target-domain calibration ratio (%)")
        ax.set_ylabel("cross-source MdALE (unified denominator, log10)")
        ax.set_title(f"Few-shot calibration, {tier} (5 seeds, frozen test set)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(ex.dir / f"calibration_curve_{tier}.png", dpi=200)
        plt.close(fig)


def main():
    cfg = load_config("adaptation.yaml")
    ex = Experiment(exp_id("EXP03", "fewshot"), {"config": cfg, "stage": "EXP-03"},
                    inputs=v1_inputs())
    ex.require_inputs()
    ex.log("EXP-03 start: target test set frozen before calibration sampling")
    feat, lab, ft, man = load_v1()
    df = merge_v1(feat, lab, ft)
    res, algo = run(df, cfg, ex)
    ex.table(res, "adaptation_metrics.csv")
    if len(algo):
        ex.table(algo, "per_algorithm_adaptation.csv")
    figures(res, ex)

    base = res[res.method == "zero_shot"].groupby(["feature_tier", "model"]).mdale_clipped.mean()
    deltas = []
    for (tier, r, method, model), g in res[res.method != "zero_shot"].groupby(
            ["feature_tier", "calibration_ratio", "method", "model"]):
        b = base.get((tier, model), float("nan"))
        a = float(g.mdale_clipped.mean())
        deltas.append({"feature_tier": tier, "calibration_ratio": r,
                       "method": method, "model": model,
                       "mdale_clipped_zero_shot": b, "mdale_clipped_adapted": a,
                       "delta_mdale_clipped": float(b - a),
                       "relative_improvement_pct": float(100 * (b - a) / b)
                       if np.isfinite(b) and b else None,
                       "sd_across_seeds": float(g.mdale_clipped.std())})
    ex.table(pd.DataFrame(deltas), "delta_r_bootstrap_ci.csv")
    ex.save_metrics(
        n_runs=int(len(res)), ratios=cfg.get("ratios", RATIOS),
        seeds=cfg.get("seeds", SEEDS), methods=METHODS,
        feature_tiers=cfg.get("feature_tiers", list(TIERS)),
        tier_definitions={k: {"n_features": len(v),
                              "includes_post_decomposition": k == "full28"}
                          for k, v in TIERS.items()},
        deltas=deltas,
        interpretation_note=(
            "full28 includes six post-decomposition descriptors derived from "
            "Clifford+T synthesis, which encode much of the target; near-zero "
            "error in that tier is a descriptor->label sanity check, not "
            "evidence of cross-source generalisation. The raw22 tier is the "
            "honest transfer result. CI across 5 calibration seeds is reported "
            "as sd; circuit-cluster bootstrap CIs live in EXP-01."),
    )
    ex.finalize()
    print("\n=== FEW-SHOT MdALE-clipped (mean over 5 seeds) ===")
    if len(res):
        print(res.pivot_table(index=["feature_tier", "calibration_ratio", "method"],
                              columns="model", values="mdale_clipped").round(4).to_string())


if __name__ == "__main__":
    main()
