"""P0 reproducibility audit (reviewer-requested five checks).

Run:
  QAIB_ROOT=<repo> .venv/bin/python v2/scripts/p0_audit.py

Writes v2/results/P0_audit_v2_20261123/ with metrics.json + per-check CSVs.
Does NOT modify any frozen V1/V2 result file.

Checks:
  A. Circuit identity / hash deduplication state.
  B. Hash-level leakage per protocol (crosssrc vs grouped).
  C. Cross-source headline numbers recomputed from per-row predictions.
  D. Grouped-protocol metrics after dropping hash-overlap test circuits.
  E. raw22 feature -> target leakage audit (correlation, exact-relation rates).
  F. 0.554 dex boundary recomputed from EXP-03 frozen CSV.
  G. EXP-04 cost accounting: what surrogate time includes, what is proxied.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v2"))

from src.common import (RAW_FEATURES, POST_DECOMP_FEATURES, EXTERNAL_SOURCE,
                        load_v1, merge_v1)
from src import metrics as M

OUT = ROOT / "v2" / "results" / "P0_audit_v2_20261123"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2026, 2027, 2028]


def _metrics_row(y_true, y_pred, floor=1.0):
    return M.all_metrics(y_true, y_pred, clipped_floor=floor)


# --------------------------------------------------------------------------- A
def audit_identity(man: pd.DataFrame, feat: pd.DataFrame) -> dict:
    present = man[man.status != "excluded"].copy() if "status" in man.columns else man.copy()
    dup = present[present.qasm_sha256.duplicated(keep=False)]
    groups = dup.groupby("qasm_sha256").agg(
        n_circuits=("circuit_id", "size"),
        sources=("source", lambda s: "|".join(sorted(set(s)))),
        algorithms=("algorithm", lambda s: "|".join(sorted(set(s))))).reset_index()
    cross_source_groups = [g for g in groups.itertuples()
                           if len(g.sources.split("|")) > 1]
    a = {
        "manifest_rows": int(len(man)),
        "feature_circuits": int(feat.circuit_id.nunique()),
        "duplicate_hash_groups": int(len(groups)),
        "duplicate_hash_circuit_rows": int(dup.circuit_id.nunique()),
        "cross_source_hash_groups": int(len(cross_source_groups)),
        "group_sources": groups.sources.value_counts().to_dict(),
        "group_algorithms": groups.algorithms.value_counts().head(10).to_dict(),
    }
    groups.to_csv(OUT / "hash_groups.csv", index=False)
    return a


# --------------------------------------------------------------------------- B
def audit_protocol_overlap(man: pd.DataFrame, pred: pd.DataFrame) -> dict:
    h = man.set_index("circuit_id")["qasm_sha256"].to_dict()
    train_ids = set(man[man.source != EXTERNAL_SOURCE].circuit_id)
    test_ids = set(man[man.source == EXTERNAL_SOURCE].circuit_id)
    train_h = {h[i] for i in train_ids if i in h}
    test_h = {h[i] for i in test_ids if i in h}

    cs = pred[(pred.protocol == "crosssrc")]
    cs_test = set(cs.circuit_id)
    cs_overlap = sorted(i for i in cs_test if h.get(i) in train_h)

    # grouped split reproduction (same as exp01: GroupShuffleSplit 0.3, seed list)
    grouped = pred[pred.protocol == "grouped"]
    g_seeds = sorted(grouped.seed.unique())
    grouped_overlap = {}
    for seed in g_seeds:
        te_ids = set(grouped[grouped.seed == seed].circuit_id)
        # train set reconstructed from manifest core; overlap = test hash in train hash
        tr_core = set(man[(man.source != EXTERNAL_SOURCE)].circuit_id) - te_ids
        tr_h = {h[i] for i in tr_core if i in h}
        ov = sorted(i for i in te_ids if h.get(i) in tr_h)
        grouped_overlap[int(seed)] = {"test_circuits": len(te_ids),
                                      "hash_overlap": len(ov),
                                      "overlap_circuits": ov[:200]}
    b = {
        "crosssrc_test_circuits": len(cs_test),
        "crosssrc_test_hash_in_train": len(cs_overlap),
        "crosssrc_overlap_ids": cs_overlap[:200],
        "grouped_per_seed_overlap": grouped_overlap,
    }
    return b


# --------------------------------------------------------------------------- C
def audit_crosssrc_recompute(pred: pd.DataFrame, frozen: pd.DataFrame) -> dict:
    rows = []
    for model in ["rf", "hgb", "ridge", "xgb", "mlp_gpu"]:
        g = pred[(pred.protocol == "crosssrc") &
                 (pred.target == "logical_t_count") & (pred.model == model)]
        if not len(g):
            continue
        m = _metrics_row(g.y_true.to_numpy(float), g.y_pred.to_numpy(float))
        fr = frozen[(frozen.protocol == "crosssrc") &
                    (frozen.target == "logical_t_count") &
                    (frozen.model == model)].iloc[0]
        rows.append({
            "model": model, "n": int(len(g)),
            "recomputed_mdape": round(m["mdape_pct"], 4),
            "frozen_mdape": round(float(fr.mdape_pct), 4),
            "recomputed_mdale": round(m["mdale"], 4),
            "frozen_mdale": round(float(fr.mdale), 4),
            "recomputed_mdale_clipped": round(m["mdale_clipped"], 4),
            "frozen_mdale_clipped": round(float(fr.mdale_clipped), 4),
            "recomputed_f10": round(m["f10_rate"], 4),
            "frozen_f10": round(float(fr.f10_rate), 4),
            "recomputed_u10": round(m["u10_rate"], 4),
            "frozen_u10": round(float(fr.u10_rate), 4),
            "zero_prediction_rate": round(m["zero_prediction_rate"], 4),
            "positive_target_coverage": round(m["positive_target_coverage"], 4),
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "crosssrc_recompute.csv", index=False)
    return {"rows": rows}


# --------------------------------------------------------------------------- D
def audit_grouped_dedup(man: pd.DataFrame, pred: pd.DataFrame, df: pd.DataFrame) -> dict:
    h = man.set_index("circuit_id")["qasm_sha256"].to_dict()
    core = df[df.source != EXTERNAL_SOURCE]
    rows = []
    for seed in SEEDS:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
        tr_idx, te_idx = next(gss.split(core, groups=core.circuit_id))
        tr_ids = set(core.iloc[tr_idx].circuit_id)
        te_ids = set(core.iloc[te_idx].circuit_id)
        tr_h = {h[i] for i in tr_ids if i in h}
        overlap = {i for i in te_ids if h.get(i) in tr_h}
        for model in ["rf", "hgb"]:
            g = pred[(pred.protocol == "grouped") & (pred.seed == seed) &
                     (pred.model == model) &
                     (pred.target == "logical_t_count")]
            if not len(g):
                continue
            base = _metrics_row(g.y_true.to_numpy(float), g.y_pred.to_numpy(float))
            gd = g[~g.circuit_id.isin(overlap)]
            dedup = _metrics_row(gd.y_true.to_numpy(float), gd.y_pred.to_numpy(float))
            rows.append({
                "seed": seed, "model": model,
                "test_circuits": g.circuit_id.nunique(),
                "overlap_circuits": len(overlap),
                "kept_after_dedup": gd.circuit_id.nunique(),
                "base_mdape": round(base["mdape_pct"], 4),
                "dedup_mdape": round(dedup["mdape_pct"], 4),
                "base_mdale_clipped": round(base["mdale_clipped"], 4),
                "dedup_mdale_clipped": round(dedup["mdale_clipped"], 4),
                "base_f10": round(base["f10_rate"], 4),
                "dedup_f10": round(dedup["f10_rate"], 4),
            })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "grouped_dedup.csv", index=False)
    return {"rows": rows}


# --------------------------------------------------------------------------- E
def audit_feature_leakage(feat: pd.DataFrame, lab: pd.DataFrame) -> dict:
    # one label row per circuit: median over synthesis epsilons
    labc = (lab.groupby("circuit_id")[["logical_t_count", "logical_t_depth",
                                       "logical_qubits"]].median().reset_index())
    d = feat.merge(labc, on="circuit_id", how="inner")
    d = d[d.logical_t_count > 0]
    y = np.log10(d.logical_t_count.to_numpy())
    records = []
    for tier, feats in [("raw22", RAW_FEATURES), ("post_decomp6", POST_DECOMP_FEATURES)]:
        for c in feats:
            if c not in d.columns:
                continue
            x = pd.to_numeric(d[c], errors="coerce")
            mask = x.notna()
            if mask.sum() < 50:
                continue
            rho = float(pd.Series(x[mask]).corr(pd.Series(y[mask]), method="spearman"))
            records.append({"tier": tier, "feature": c,
                            "spearman_vs_logTcount": round(rho, 4),
                            "n": int(mask.sum())})
    corr = pd.DataFrame(records).sort_values("spearman_vs_logTcount",
                                             key=lambda s: s.abs(), ascending=False)
    corr.to_csv(OUT / "feature_correlation.csv", index=False)

    # exact / near-exact relation between raw T-family counts and the label
    rel = {}
    for c in ["t_count_orig", "tdg_count_orig", "ccx_count_orig", "rz_count_orig"]:
        if c not in d.columns:
            continue
        x = pd.to_numeric(d[c], errors="coerce")
        yv = d.logical_t_count.to_numpy()
        ratio = (x.to_numpy() + 1) / (yv + 1)
        rel[c] = {
            "median_ratio_(x+1)/(label+1)": round(float(np.median(ratio)), 4),
            "exact_equal_fraction": round(float(np.mean(x.to_numpy() == yv)), 4),
            "within_20pct_fraction": round(float(np.mean(np.abs(ratio - 1) <= 0.2)), 4),
            "spearman": round(float(pd.Series(x).corr(pd.Series(yv), method="spearman")), 4),
        }
    # per-source correlation of the strongest raw feature
    src_corr = {}
    for src, g in d.groupby("source"):
        src_corr[src] = {c: round(float(np.corrcoef(
            pd.to_numeric(g[c], errors="coerce"),
            np.log10(g.logical_t_count))[0, 1]), 4)
            for c in ["t_count_orig", "rz_count_orig"] if c in g.columns}
    return {"relation_to_label": rel, "per_source_pearson": src_corr,
            "top_correlated": corr.head(10).to_dict("records"),
            "n_circuits_with_positive_label": int(len(d))}


# --------------------------------------------------------------------------- F
def audit_boundary_0554() -> dict:
    ad = pd.read_csv(ROOT / "v2/results/EXP03_fewshot_v2_20261110/adaptation_metrics.csv")
    r = ad[(ad.feature_tier == "raw22") & (ad.method == "zero_shot")]
    return {
        "n_runs": int(len(r)),
        "mean_mdale_clipped": round(float(r.mdale_clipped.mean()), 6),
        "median_mdale_clipped": round(float(r.mdale_clipped.median()), 6),
        "yaml_headline": 0.5539774203252836,
        "matches_yaml": bool(np.isclose(r.mdale_clipped.mean(), 0.5539774203252836)),
    }


# --------------------------------------------------------------------------- G
def audit_cost_accounting() -> dict:
    w = pd.read_csv(ROOT / "v2/results/EXP04_cost_v2_20261110/workload_scaling.csv")
    pt = pd.read_csv(ROOT / "v2/results/EXP04_cost_v2_20261110/pipeline_timing.csv")
    raw = pt[pt.pipeline == "C_surrogate_raw"]
    full = pt[pt.pipeline == "C_surrogate_full"]
    med = lambda col, d: float(d[col].median()) if col in d.columns else None
    return {
        "surrogate_raw_stages_measured": ["parse", "raw_feature", "model_training(amortised)",
                                         "inference x K"],
        "median_stage_seconds_raw": {c: med(c + "_time", raw) for c in
                                     ["parse", "raw_feature", "model_training", "inference"]},
        "median_stage_seconds_full": {c: med(c + "_time", full) for c in
                                      ["parse", "transpile", "decompose", "inference"]},
        "training_amortisation_circuits": 1000,
        "proxy_notes": [
            "model_training time in EXP-04 is a one-off linear-algebra proxy "
            "(X.T@X), divided by 1000 amortisation circuits; it is NOT a real "
            "fit_seconds measurement. Real model fit times are recorded per run "
            "in EXP-01 predict_seconds/fit_seconds.",
            "surrogate inference uses a dummy-weight matmul, not the trained "
            "model's predict() call; inference cost is a lower-bound proxy.",
            "No model deploy/load cost, no per-new-program retraining cost, and "
            "no data-preprocessing beyond raw feature extraction are charged.",
        ],
        "break_even_K": w[w.pipeline.str.startswith("C")][
            ["pipeline", "configuration_count", "median_total_time",
             "median_speedup_vs_A", "throughput_configs_per_s"]].to_dict("records"),
    }


def main():
    feat, lab, ft, man = load_v1()
    df = merge_v1(feat, lab, ft)
    pred = pd.read_parquet(ROOT / "v2/results/EXP01_metric_audit_v2_20261110/predictions_all.parquet")
    frozen = pd.read_csv(ROOT / "v2/results/EXP01_metric_audit_v2_20261110/metrics_by_protocol.csv")

    report = {
        "A_identity": audit_identity(man, feat),
        "B_protocol_overlap": audit_protocol_overlap(man, pred),
        "C_crosssrc_recompute": audit_crosssrc_recompute(pred, frozen),
        "D_grouped_dedup": audit_grouped_dedup(man, pred, df),
        "E_feature_leakage": audit_feature_leakage(feat, lab),
        "F_boundary_0554": audit_boundary_0554(),
        "G_cost_accounting": audit_cost_accounting(),
    }
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str)[:6000])


if __name__ == "__main__":
    main()
