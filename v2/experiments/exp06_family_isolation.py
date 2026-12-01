"""EXP-06: family-isolated few-shot adaptation (P1-1).

EXP-03 draws its calibration set from circuits disjoint at the ``circuit_id``
level, but calibration and test circuits can still share an algorithm family.
This experiment closes that channel: for every seed, the QCircuitBench target
corpus is split by *algorithm family* before any calibration circuit is drawn.
Calibration circuits come only from pool families; test circuits belong to
held-out families. Two family granularities are recorded:

  * ``algorithm``     the raw label (e.g. ``grover_n14``, ``grover_n13``)
  * ``family_coarse`` prefix after stripping a trailing ``_n<digits>`` so the
                      parameterised Grover variants count as one family.

The source pool is MQT_Bench; the target is QCircuitBench. Methods and tiers
match EXP-03 so the contrast (family-isolated vs circuit-disjoint) isolates the
family-leakage channel.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import (EXTERNAL_SOURCE, Experiment,
                        POST_DECOMP_FEATURES, RAW_FEATURES, V2RES, exp_id,
                        get_feature_columns, load_config, load_v1, merge_v1, v1_inputs)
from src import metrics as M
from src.models import available_models, fit_predict, to_resource_space

TIERS = {
    "raw22": RAW_FEATURES,
    "full28": list(RAW_FEATURES) + list(POST_DECOMP_FEATURES),
}
COARSE_RE = re.compile(r"_n\d+$")


def coarse_family(algo: str) -> str:
    return COARSE_RE.sub("", str(algo))


def family_split(qcb: pd.DataFrame, seed: int, test_frac: float):
    """Split target circuits into held-out test families and pool families."""
    rng = np.random.default_rng(seed)
    fam_size = qcb.groupby("family_coarse").circuit_id.nunique()
    order = list(rng.permutation(fam_size.index))
    total = int(fam_size.sum())
    test_fams, pool_fams, cum = set(), set(), 0
    for f in order:
        if cum / total < test_frac:
            test_fams.add(f)
            cum += int(fam_size[f])
        else:
            pool_fams.add(f)
    # Guard: every family must land somewhere, and both sides must be nonempty.
    assert test_fams and pool_fams
    test = qcb[qcb.family_coarse.isin(test_fams)]
    pool = qcb[qcb.family_coarse.isin(pool_fams)]
    assert not (set(test.family_coarse) & set(pool.family_coarse))
    return pool, test, test_fams, pool_fams


def run(df: pd.DataFrame, cfg: dict, ex: Experiment):
    wanted = cfg.get("models", ["ridge", "rf", "hgb"])
    models = [m for m in wanted if m in available_models()]
    ratios = cfg.get("ratios", [0.0])
    seeds = cfg.get("seeds", [0])
    tier_names = cfg.get("feature_tiers", list(TIERS))
    min_cal = int(cfg.get("minimum_calibration_circuits", 50))
    test_frac = float(cfg.get("test_family_fraction", 0.30))

    qcb = df[df.source == EXTERNAL_SOURCE].copy()
    qcb["family_coarse"] = qcb.algorithm.map(coarse_family)
    src = df[df.source != EXTERNAL_SOURCE]
    ex.log(f"source rows={len(src)} circuits={src.circuit_id.nunique()}; "
           f"target rows={len(qcb)} circuits={qcb.circuit_id.nunique()}; "
           f"coarse families={qcb.family_coarse.nunique()}")

    rows, fam_rows, split_rows = [], [], []
    for seed in seeds:
        pool, test, test_fams, pool_fams = family_split(qcb, seed, test_frac)
        pool_ids = sorted(pool.circuit_id.unique())
        test_ids = set(test.circuit_id.unique())
        split_rows.append({
            "seed": seed, "n_test_families": len(test_fams),
            "n_pool_families": len(pool_fams),
            "n_test_circuits": len(test_ids), "n_pool_circuits": len(pool_ids),
            "n_test_rows": int(len(test)),
            "test_families": ";".join(sorted(test_fams)),
            "pool_families": ";".join(sorted(pool_fams)),
            "family_overlap": 0,
        })
        ex.log(f"seed={seed}: test families={len(test_fams)} "
               f"({len(test_ids)} circuits), pool families={len(pool_fams)} "
               f"({len(pool_ids)} circuits)")
        y_te = test.logical_t_count.to_numpy(dtype=float)

        for tier in tier_names:
            cols = get_feature_columns(tier, df)
            rng = np.random.default_rng(seed)
            pool_order = list(rng.permutation(pool_ids))
            for r in ratios:
                n_cal = int(round(len(pool_order) * r))
                cal_ids = set(pool_order[:n_cal])
                cal = qcb[qcb.circuit_id.isin(cal_ids)]
                for method in cfg.get("methods", []):
                    if method == "zero_shot":
                        if r != 0.0:
                            continue
                    elif r == 0.0:
                        continue
                    for model in models:
                        if method == "zero_shot":
                            tr, w = src, None
                        elif method == "target_only":
                            if len(cal_ids) < min_cal:
                                continue
                            tr, w = cal, None
                        elif method == "target_augmentation":
                            tr = pd.concat([src, cal], ignore_index=True)
                            w = np.ones(len(tr))
                            w[len(src):] = float(cfg.get("calibration_weight", 5.0))
                        else:  # mixed_source
                            tr, w = pd.concat([src, cal], ignore_index=True), None
                        try:
                            res = fit_predict(tr[cols],
                                              tr.logical_t_count.to_numpy(),
                                              test[cols], model, seed=0,
                                              sample_weight=w)
                            yp = to_resource_space(res.y_pred_log, y_te)
                        except Exception as exc:
                            ex.log(f"  SKIP {tier} seed={seed} r={r} "
                                   f"{method}/{model}: {type(exc).__name__}: {exc}")
                            continue
                        rec = {"feature_tier": tier, "seed": seed,
                               "calibration_ratio": r, "method": method,
                               "model": model, "n_source": len(src),
                               "n_calibration": len(cal),
                               "n_cal_circuits": len(cal_ids),
                               "n_test": len(test),
                               "n_test_families": len(test_fams),
                               "n_pool_families": len(pool_fams),
                               "training_time": res.fit_seconds,
                               "inference_time": res.predict_seconds,
                               "device": res.device,
                               "family_overlap": 0}
                        rec.update(M.all_metrics(y_te, yp))
                        rows.append(rec)
                        tmp = pd.DataFrame({"family": test.family_coarse.to_numpy(),
                                             "y_true": y_te, "y_pred": yp})
                        for fam, g in tmp.groupby("family"):
                            if len(g) >= 30:
                                fam_rows.append({
                                    "feature_tier": tier, "seed": seed,
                                    "calibration_ratio": r, "method": method,
                                    "model": model, "family": fam, "n": len(g),
                                    "mdale": M.mdale(g.y_true, g.y_pred),
                                    "mdale_clipped":
                                        M.mdale_clipped(g.y_true, g.y_pred),
                                    "u10_rate": M.underestimation_rate(
                                        g.y_true, g.y_pred)})
            ex.log(f"  {tier} seed={seed} done")
    return pd.DataFrame(rows), pd.DataFrame(fam_rows), pd.DataFrame(split_rows)


def load_circuit_disjoint_baseline(ex: Experiment) -> pd.DataFrame:
    """Aggregate the frozen EXP-03 (circuit-level disjoint) run for contrast."""
    src = V2RES / "EXP03_fewshot_v2_20261110" / "adaptation_metrics.csv"
    if not src.exists():
        ex.log(f"baseline not found: {src}")
        return pd.DataFrame()
    d = pd.read_csv(src)
    agg = (d.groupby(["feature_tier", "calibration_ratio", "method", "model"])
           .agg(mdale_clipped_mean=("mdale_clipped", "mean"),
                mdale_clipped_median=("mdale_clipped", "median"),
                seed_sd=("mdale_clipped", "std"),
                n_runs=("mdale_clipped", "size"))
           .reset_index())
    agg["split_protocol"] = "circuit_disjoint_EXP03"
    return agg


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
        ax.set_ylabel("family-isolated MdALE-clipped (log10)")
        n_seeds = int(res.seed.nunique())
        ax.set_title(f"Family-isolated adaptation, {tier} ({n_seeds} seeds)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(ex.dir / f"family_isolation_curve_{tier}.png", dpi=200)
        plt.close(fig)


def main():
    cfg = load_config("family_isolation.yaml")
    ex = Experiment(exp_id("EXP06", "family_isolation"),
                    {"config": cfg, "stage": "EXP-06"},
                    inputs=v1_inputs())
    ex.require_inputs()
    ex.log("EXP-06 start: calibration/test separated by algorithm family")
    feat, lab, ft, man = load_v1()
    df = merge_v1(feat, lab, ft)
    res, fam, splits = run(df, cfg, ex)
    ex.table(res, "family_isolation_metrics.csv")
    if len(fam):
        ex.table(fam, "per_family_metrics.csv")
    ex.table(splits, "family_split_audit.csv")
    base = load_circuit_disjoint_baseline(ex)
    if len(base):
        ex.table(base, "circuit_disjoint_baseline_exp03.csv")
    figures(res, ex)

    summary = {}
    if len(res):
        zs = res[res.method == "zero_shot"].groupby(["feature_tier", "model"])
        summary["zero_shot"] = zs.mdale_clipped.agg(["mean", "median"]).to_dict("index")
        adapt = res[res.method != "zero_shot"]
        if len(adapt):
            summary["adapted_best"] = (adapt.groupby(
                ["feature_tier", "method", "model"])
                .mdale_clipped.agg(["mean", "min", "size"])
                .reset_index().to_dict("records"))
    ex.save_metrics(
        n_runs=int(len(res)), ratios=cfg.get("ratios"), seeds=cfg.get("seeds"),
        methods=cfg.get("methods"), models=cfg.get("models"),
        feature_tiers=cfg.get("feature_tiers"),
        split_audit=splits.to_dict("records"),
        interpretation_note=(
            "Calibration and test circuits share no algorithm family "
            "(algorithm and coarse prefix levels). Near-zero error under this "
            "protocol would indicate real transfer; a large gap to the "
            "circuit-disjoint EXP-03 baseline means EXP-03's near-zero "
            "few-shot results were family leakage, not transfer."))
    ex.finalize()
    if len(res):
        print("\n=== FAMILY-ISOLATED MdALE-clipped (mean over seeds) ===")
        print(res.pivot_table(index=["feature_tier", "calibration_ratio", "method"],
                              columns="model",
                              values="mdale_clipped").round(4).to_string())


if __name__ == "__main__":
    main()
