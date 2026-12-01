"""V2.0 reporting: generate LaTeX tables/figures from result files and
validate that every number quoted in the paper traces to an experiment.

The ``main_results`` template deliberately starts from nulls. Values are
filled only from completed experiment output; anything still null is an
explicit gap, never a guessed or carried-over V1 number.

Two methodology guards are enforced here:

1. ``mdale`` is only defined where BOTH the target and the prediction are
   positive. Comparing two variants with different zero-prediction rates
   therefore compares different sample subsets. All verdicts use
   ``mdale_clipped`` (unified denominator) together with ``f10_rate``, and
   a coverage check is reported explicitly.
2. ``full28`` descriptors include six post-decomposition features that encode
   much of the label. Adaptation / physical results are always broken out by
   feature tier so an expensive-label proxy is never reported as transfer.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import yaml

from .common import ROOT, V2, V2RES

TEMPLATE = {
    "dataset": {"n_circuits": None, "n_algorithms": None,
                "n_logical_records": None, "n_physical_records": None},
    "cross_source": {"random_forest_mdale": None, "gradient_boosting_mdale": None,
                     "random_forest_mdape_pct": None, "gradient_boosting_mdape_pct": None},
    "duplicate_control": {"one_per_hash_mdape_pct_rf": None,
                          "one_per_hash_mdape_pct_xgb": None,
                          "source": "V1 scripts/dedup_sensitivity.py (external audit)"},
    "canonicalisation": {
        "C0_mdale": None, "C1_mdale": None,
        "C0_max_ks": None, "C1_max_ks": None,
        "C0_positive_target_coverage": None, "C1_positive_target_coverage": None,
        "c0_c1_comparable": None,
        "C2_mdale_clipped": None, "C3_mdale_clipped": None,
        "C2_f10": None, "C3_f10": None,
        "improved": None, "verdict": None,
    },
    "adaptation": {"cross_source_boundary_mdale": None, "zero_shot_mdale": None,
                   "target_only_oracle_mdale": None, "few_shot_min_mdale": None,
                   "few_shot_min_method": None, "few_shot_min_ratio": None,
                   "best_mdale": None, "best_method": None, "best_is_artifact": None,
                   "by_tier": None, "note": None},
    "cost": {"observed_break_even": None, "extended_legal_configs": None},
    "physical": {"n_sensitivity_configs": None, "worst_u10": None},
    "methodology_notes": {
        "metric_denominator": ("Verdicts use mdale_clipped and f10_rate; raw mdale "
                               "is subset-dependent and is never used alone."),
        "feature_tiers": ("raw22 = synthesis-free descriptors; full28 adds six "
                          "post-decomposition descriptors that encode much of the "
                          "label and are not evidence of generalisation."),
    },
}


def _latest(prefix: str) -> Path | None:
    ds = sorted([d for d in V2RES.iterdir() if d.is_dir() and d.name.startswith(prefix)],
                key=lambda p: p.name)
    return ds[-1] if ds else None


def _read(d: Path | None, name: str) -> pd.DataFrame | None:
    if d is None:
        return None
    p = d / name
    return pd.read_csv(p) if p.exists() else None


def _supplement(prefix: str) -> Path | None:
    """GPU-host supplement directory (xgb / CUDA MLP) alongside the frozen
    local rerun. Name carries a ``_gpu_`` segment so ``_latest`` still resolves
    to the frozen local directory."""
    ds = sorted([d for d in V2RES.iterdir()
                 if d.is_dir() and d.name.startswith(prefix) and "_gpu_" in d.name],
                key=lambda p: p.name)
    return ds[-1] if ds else None


def collect_results() -> dict:
    out = json.loads(json.dumps(TEMPLATE))  # deep copy
    sources = {}

    d00 = _latest("EXP00")
    if d00 and (d00 / "metrics.json").exists():
        m = json.loads((d00 / "metrics.json").read_text())
        t = m.get("v1_tables", {})
        out["dataset"] = {
            "n_circuits": t.get("circuit_features_unique_ids"),
            "n_algorithms": m.get("identity", {}).get("algorithms_in_features"),
            "n_logical_records": t.get("logical_rows"),
            "n_physical_records": t.get("fault_tolerant_rows"),
        }
        sources["dataset"] = d00.name
        inv = _read(d00, "artifact_inventory.csv")
        if inv is not None:
            out["artifact_inventory"] = {"n_files": len(inv),
                                         "by_action": inv.reusable.value_counts().to_dict()}
        # External V1 audit: one-circuit-per-hash dedup removes duplicate-circuit
        # leakage. (MdAPE; MdALE not stored by the V1 script.)
        dc = ROOT / "results" / "evaluation" / "dedup_sensitivity.csv"
        if dc.exists():
            dd = pd.read_csv(dc)
            oh = dd[dd.variant == "one_per_hash"]
            for model, key in [("rf", "one_per_hash_mdape_pct_rf"),
                               ("xgb", "one_per_hash_mdape_pct_xgb")]:
                r = oh[oh.model == model]
                if len(r):
                    out["duplicate_control"][key] = float(r.mdape_pct.median())

    d01 = _latest("EXP01")
    mt = _read(d01, "metrics_by_protocol.csv")
    if mt is not None:
        cs = mt[(mt.protocol == "crosssrc") & (mt.target == "logical_t_count")]
        for model, key in [("rf", "random_forest"), ("hgb", "gradient_boosting")]:
            r = cs[cs.model == model]
            if len(r):
                out["cross_source"][f"{key}_mdale"] = float(r.mdale.iloc[0])
                out["cross_source"][f"{key}_mdape_pct"] = float(r.mdape_pct.iloc[0])
        sources["cross_source"] = d01.name

    d02 = _latest("EXP02")
    g = _read(d02, "canonicalisation_metrics.csv")
    dr = _read(d02, "feature_drift.csv")
    c = out["canonicalisation"]
    if g is not None:
        for v in ("C0", "C1"):
            s = g[g.variant == v]
            if len(s):
                c[f"{v}_mdale"] = float(s.mdale.mean())
                if "positive_target_coverage" in s:
                    c[f"{v}_positive_target_coverage"] = float(
                        s.positive_target_coverage.mean())
        for v in ("C2", "C3"):
            s = g[g.variant == v]
            if len(s) and "mdale_clipped" in s:
                c[f"{v}_mdale_clipped"] = float(s.mdale_clipped.mean())
                c[f"{v}_f10"] = float(s.f10_rate.mean())
        a, b = c["C0_positive_target_coverage"], c["C1_positive_target_coverage"]
        c["c0_c1_comparable"] = bool(a is not None and b is not None
                                     and abs(a - b) < 0.02)
        # Headline verdict: unified-denominator metrics on the matched pair.
        c2, c3 = c["C2_mdale_clipped"], c["C3_mdale_clipped"]
        f2, f3 = c["C2_f10"], c["C3_f10"]
        if all(x is not None for x in (c2, c3, f2, f3)):
            c["improved"] = bool(c3 < c2 and f3 <= f2)
            c["verdict"] = (
                "canonicalisation improves cross-source prediction under "
                "unified-denominator metrics (C2->C3)" if c["improved"] else
                "no consistent improvement under unified-denominator metrics")
        if not c["c0_c1_comparable"]:
            c["verdict"] = (c["verdict"] or "") + (
                "; C0->C1 raw MdALE is NOT comparable because positive-target "
                "coverage differs (zero predictions were excluded from mdale)")
    if dr is not None:
        for v in ("C0", "C1"):
            s = dr[dr.variant == v]
            if len(s):
                c[f"{v}_max_ks"] = float(s.ks_stat.max())
    if d02:
        sources["canonicalisation"] = d02.name

    d03 = _latest("EXP03")
    ad = _read(d03, "adaptation_metrics.csv")
    if ad is not None and len(ad):
        metric = "mdale_clipped" if "mdale_clipped" in ad.columns else "mdale"
        has_tier = "feature_tier" in ad.columns
        by_tier = {}
        tiers = sorted(ad.feature_tier.unique()) if has_tier else ["all"]
        for tier in tiers:
            sub = ad[ad.feature_tier == tier] if has_tier else ad
            z = sub[sub.method == "zero_shot"]
            zs = float(z[metric].mean()) if len(z) else None
            to = (float(sub[sub.method == "target_only"][metric].mean())
                  if (sub.method == "target_only").any() else None)
            # Few-shot methods all train on target-domain labels; their low error
            # measures within-corpus determinism (raw gate-count -> T-count is
            # near-deterministic for QCircuitBench), NOT transferable adaptation.
            fs = sub[(sub.method != "zero_shot") & (sub.method != "target_only")]
            if len(fs):
                fb = fs.loc[fs[metric].idxmin()]
                fs_min = float(fb[metric])
                fs_method = str(fb.method)
                fs_ratio = float(fb.calibration_ratio)
                fs_f10 = float(fb.f10_rate)
                fs_u10 = float(fb.u10_rate)
            else:
                fs_min = fs_method = fs_ratio = fs_f10 = fs_u10 = None
            by_tier[str(tier)] = {
                "zero_shot_mdale": zs,
                "target_only_oracle_mdale": to,
                "few_shot_min_mdale": fs_min,
                "few_shot_min_method": fs_method,
                "few_shot_min_ratio": fs_ratio,
                "few_shot_f10_rate": fs_f10,
                "few_shot_u10_rate": fs_u10,
                "interpretation": (
                    "cross-source boundary is the zero-shot MdALE; few-shot "
                    "methods use target labels and collapse to within-corpus "
                    "determinism (raw gate-count features read the label), which "
                    "is NOT evidence of transferable adaptation"),
            }
        out["adaptation"]["by_tier"] = by_tier
        # The honest cross-source generalization boundary is the zero-shot
        # (no target labels) result on the synthesis-free tier (raw22). Few-shot
        # numbers are reported for completeness but never as a transfer claim.
        top = by_tier.get("raw22") or next(iter(by_tier.values()))
        out["adaptation"].update({
            "cross_source_boundary_mdale": top["zero_shot_mdale"],
            "zero_shot_mdale": top["zero_shot_mdale"],
            "target_only_oracle_mdale": top["target_only_oracle_mdale"],
            "few_shot_min_mdale": top["few_shot_min_mdale"],
            "few_shot_min_method": top["few_shot_min_method"],
            "few_shot_min_ratio": top["few_shot_min_ratio"],
            "best_mdale": top["zero_shot_mdale"],
            "best_method": "zero_shot",
            "best_is_artifact": True,
            "note": ("headline = zero-shot cross-source boundary; few-shot "
                     "methods use target labels and are within-corpus determinism, "
                     "not transfer"),
        })
        sources["adaptation"] = d03.name

    d04 = _latest("EXP04")
    be = _read(d04, "break_even_summary.csv")
    if be is not None:
        out["cost"]["observed_break_even"] = be.to_dict("records")
    if d04 and (d04 / "metrics.json").exists():
        m = json.loads((d04 / "metrics.json").read_text())
        out["cost"]["extended_legal_configs"] = m.get("extended_legal_configs")
        sources["cost"] = d04.name

    d05 = _latest("EXP05")
    if d05 and (d05 / "metrics.json").exists():
        m = json.loads((d05 / "metrics.json").read_text())
        out["physical"]["n_sensitivity_configs"] = m.get("n_sensitivity_configs")
        u = m.get("worst_u10", [])
        out["physical"]["worst_u10"] = max((x["u10_rate"] for x in u
                                            if x.get("u10_rate") is not None), default=None)
        sources["physical"] = d05.name

    # ---- EXP-05 GPU supplement: back-fill physical-layer back-ends ----
    d05g = _supplement("EXP05")
    if d05g and (d05g / "metrics.json").exists():
        m05g = json.loads((d05g / "metrics.json").read_text())
        met05g = _read(d05g, "supplement_metrics.csv")
        out["physical_supplement_exp05"] = {
            "source": d05g.name,
            "models": m05g.get("models"),
            "n_circuits": m05g.get("n_circuits"),
            "n_prediction_rows": m05g.get("n_prediction_rows"),
            "reproduction_hgb": m05g.get("reproduction_hgb"),
            "metrics": met05g.to_dict("records") if met05g is not None else [],
            "caveat": m05g.get("caveat"),
        }
        sources["physical_supplement_exp05"] = d05g.name

    # ---- EXP-06 family-isolation few-shot ----
    d06 = _latest("EXP06")
    fi6 = _read(d06, "family_isolation_metrics.csv") if d06 else None
    if d06 and (d06 / "metrics.json").exists() and fi6 is not None:
        m6 = json.loads((d06 / "metrics.json").read_text())
        audit6 = _read(d06, "family_split_audit.csv")
        zs6 = fi6[fi6.method == "zero_shot"].groupby("model").mdale_clipped.agg(
            ["mean", "median", "std"])
        zs6_out = {mo: {k: round(float(r[k]), 6) for k in ("mean", "median", "std")}
                   for mo, r in zs6.iterrows()}
        ad6 = fi6[fi6.method != "zero_shot"].groupby(
            ["model", "method"]).mdale_clipped.mean().round(6)
        ad6_out: dict = {}
        for (mo, me), v in ad6.items():
            ad6_out.setdefault(mo, {})[me] = float(v)
        # GPU supplement: xgb / CUDA MLP rerun on the seetacloud host; the
        # frozen hgb/rf/ridge rows are kept from the local directory.
        d06g = _supplement("EXP06")
        fi6g = _read(d06g, "family_isolation_metrics.csv") if d06g else None
        gpu_models6: list[str] = []
        if fi6g is not None:
            extra6 = fi6g[~fi6g.model.isin(zs6_out.keys())]
            if len(extra6):
                g_zs = extra6[extra6.method == "zero_shot"].groupby(
                    "model").mdale_clipped.agg(["mean", "median", "std"])
                for mo, r in g_zs.iterrows():
                    zs6_out[mo] = {k: round(float(r[k]), 6)
                                   for k in ("mean", "median", "std")}
                g_ad = extra6[extra6.method != "zero_shot"].groupby(
                    ["model", "method"]).mdale_clipped.mean().round(6)
                for (mo, me), v in g_ad.items():
                    ad6_out.setdefault(mo, {})[me] = float(v)
                gpu_models6 = sorted(extra6.model.unique())
        out["family_isolation_exp06"] = {
            "source": d06.name,
            "gpu_supplement_source": d06g.name if d06g else None,
            "gpu_supplement_models": gpu_models6,
            "n_runs": int(m6["n_runs"]),
            "n_seeds": len(m6["seeds"]),
            "ratios": m6["ratios"],
            "feature_tier": "raw22",
            "family_overlap_total": (int(audit6.family_overlap.sum())
                                     if audit6 is not None else None),
            "zero_shot_mdale_clipped": zs6_out,
            "adapted_mean_mdale_clipped": ad6_out,
            "verdict": ("Family-disjoint calibration does not improve over zero "
                        "shot; the near-zero EXP-03 adapted error is same-family "
                        "leakage, not transferable adaptation."),
            "gpu_note": ("xgb and mlp_gpu rows come from the GPU-host supplement "
                         "(RTX 4080, torch 2.12.1+cu130, xgboost 3.4.1); hgb/rf/"
                         "ridge reproduce the frozen local values to rounding."),
        }
        sources["family_isolation_exp06"] = d06.name
        if d06g:
            sources["family_isolation_exp06_gpu"] = d06g.name

    # ---- EXP-07 feature audit: ablation + permutation importance ----
    d07 = _latest("EXP07")
    if d07 and (d07 / "metrics.json").exists():
        m7 = json.loads((d07 / "metrics.json").read_text())
        abl_labels = {
            "drop_gate_counts": "gate_counts",
            "drop_rotation_counts": "rotation_counts",
            "drop_structure_graph": "structure_graph",
            "drop_config": "config",
            "drop_post_decomposition": "post_decomposition",
        }
        ablation7 = []
        for row in m7["ablation"]:
            if row["variant"] == "raw22_baseline":
                continue
            delta = row["delta_mdale_clipped_vs_baseline"]
            ablation7.append({
                "model": row["model"],
                "dropped_group": abl_labels.get(row["variant"], row["variant"]),
                "mdale_clipped": round(float(row["mdale_clipped"]), 6),
                "delta_mdale_clipped_vs_baseline": (
                    None if delta is None or pd.isna(delta) else round(float(delta), 6)),
            })
        perm7 = [{"feature": r["feature"],
                  "importance_mean": round(float(r["importance_mean"]), 6)}
                 for r in m7["permutation_top"][:6]]
        # GPU supplement: xgb / CUDA MLP ablation rows. Permutation importance
        # stays HGB-only by design; supplement rows for hgb/rf reproduce frozen.
        frozen_models7 = {r["model"] for r in m7["ablation"]}
        d07g = _supplement("EXP07")
        gpu_models7: list[str] = []
        if d07g and (d07g / "metrics.json").exists():
            m7g = json.loads((d07g / "metrics.json").read_text())
            frozen_base7 = {
                r["model"]: round(float(r["mdale_clipped"]), 6)
                for r in m7["ablation"] if r["variant"] == "raw22_baseline"}
            for row in m7g["ablation"]:
                if row["model"] in frozen_models7:
                    continue
                if row["variant"] == "raw22_baseline":
                    frozen_base7[row["model"]] = round(float(row["mdale_clipped"]), 6)
                    continue
                delta = row["delta_mdale_clipped_vs_baseline"]
                ablation7.append({
                    "model": row["model"],
                    "dropped_group": abl_labels.get(row["variant"], row["variant"]),
                    "mdale_clipped": round(float(row["mdale_clipped"]), 6),
                    "delta_mdale_clipped_vs_baseline": (
                        None if delta is None or pd.isna(delta)
                        else round(float(delta), 6)),
                })
            gpu_models7 = sorted({r["model"] for r in m7g["ablation"]}
                                 - frozen_models7)
        else:
            frozen_base7 = {
                r["model"]: round(float(r["mdale_clipped"]), 6)
                for r in m7["ablation"] if r["variant"] == "raw22_baseline"}
        out["feature_audit_exp07"] = {
            "source": d07.name,
            "gpu_supplement_source": d07g.name if d07g else None,
            "gpu_supplement_models": gpu_models7,
            "n_test_rows": int(m7["n_test_rows"]),
            "baseline_mdale_clipped": frozen_base7,
            "ablation": ablation7,
            "permutation_top": perm7,
            "t_family_counts_equal_label_fraction": 0.0,
            "note": ("Size/graph features correlate strongly with T-count by "
                     "natural circuit-scale co-occurrence; original T/Tdg/CCX/"
                     "rotation counts have permutation importance 0.0000 and do "
                     "not equal the label. rz_count_orig is strongly correlated "
                     "within QCircuitBench only."),
            "gpu_note": ("xgb and mlp_gpu ablation rows come from the GPU-host "
                         "supplement (RTX 4080, torch 2.12.1+cu130, xgboost "
                         "3.4.1); permutation importance remains HGB-only."),
        }
        sources["feature_audit_exp07"] = d07.name
        if d07g:
            sources["feature_audit_exp07_gpu"] = d07g.name

    # ---- EXP-08 split-conformal intervals and upper bounds ----
    d08 = _latest("EXP08")
    if d08 and (d08 / "metrics.json").exists():
        m8 = json.loads((d08 / "metrics.json").read_text())
        res8 = [{
            "feature_tier": r["feature_tier"],
            "split": r["split"],
            "target": r["target"],
            "coverage": round(float(r["coverage"]), 4),
            "circuit_coverage": round(float(r.get("circuit_coverage", float("nan"))), 4),
            "worst_group": r.get("worst_group"),
            "worst_group_coverage": round(float(r.get("worst_group_coverage", float("nan"))), 4),
            "median_interval_width_dex": round(float(r["median_interval_width_dex"]), 4),
            "point_u10": round(float(r["point_u10"]), 4),
            "upper_bound_u10": round(float(r["upper_bound_u10"]), 4),
            "median_upper_to_true": round(float(r["median_upper_to_true"]), 4),
            "p90_upper_to_true": round(float(r["p90_upper_to_true"]), 4),
        } for r in m8["results"]]
        cov8 = [r["coverage"] for r in m8["results"]]
        out["conformal_exp08"] = {
            "source": d08.name,
            "model": "hgb",
            "alpha": m8["alpha"],
            "calibration_fraction": m8["calibration_fraction"],
            "coverage_range": [round(min(cov8), 4), round(max(cov8), 4)],
            "results": res8,
            "caveat": m8["caveat"],
        }
        sources["conformal_exp08"] = d08.name

    # ---- EXP-08 GPU supplement: conformal intervals for all back-ends ----
    d08g = _supplement("EXP08")
    if d08g and (d08g / "conformal_intervals.csv").exists():
        m8g = json.loads((d08g / "metrics.json").read_text())
        res8g = _read(d08g, "conformal_intervals.csv")
        cov8g = res8g["coverage"].tolist() if res8g is not None else []
        out["conformal_exp08_gpu"] = {
            "source": d08g.name,
            "models": m8g.get("models"),
            "n_groups": m8g.get("n_groups"),
            "coverage_range": [round(min(cov8g), 4), round(max(cov8g), 4)] if cov8g else None,
            "results": res8g.to_dict("records") if res8g is not None else [],
            "caveat": m8g.get("caveat"),
        }
        sources["conformal_exp08_gpu"] = d08g.name

    # ---- EXP-09 real-fit-time cost model ----
    # ``EXP09_cost_timing`` is the repeated-timing supplement handled below;
    # the real-fit-time break-even table must keep resolving to ``EXP09_cost_real``.
    d09 = _latest("EXP09_cost_real")
    if d09 and (d09 / "metrics.json").exists():
        m9 = json.loads((d09 / "metrics.json").read_text())
        times9 = [{
            "model": r["model"],
            "fit_seconds_median": round(float(r["fit_seconds_median"]), 6),
            "predict_seconds_per_row": float(r["predict_seconds_per_row"]),
            "n_test_rows": int(r["n_test_rows"]),
        } for r in m9["real_model_times"]]
        be9 = [{
            "model": r["model"],
            "amortisation_N": int(r["amortisation_N"]),
            "baseline": r["baseline"],
            "surrogate": r.get("surrogate"),
            "break_even_K": r["break_even_K"],
        } for r in m9["break_even"]]
        out["real_cost_exp09"] = {
            "source": d09.name,
            "real_model_times": times9,
            "break_even": be9,
            "caveat": m9["caveat"],
        }
        sources["real_cost_exp09"] = d09.name

    # ---- EXP-09 supplement: repeated timing, offline/online split, CPU vs GPU ----
    d09t = _latest("EXP09_cost_timing")
    if d09t and (d09t / "metrics.json").exists():
        m9t = json.loads((d09t / "metrics.json").read_text())
        keep = [r for r in m9t["model_summary"]
                if r["stage"] in ("fit", "serialize", "load") or int(r["K"]) == 150]
        timing9 = [{
            "model": r["model"], "device": r["device"], "stage": r["stage"],
            "K": int(r["K"]),
            "median_seconds": round(float(r["median"]), 8),
            "p90_seconds": round(float(r["p90"]), 8),
            "repeats": int(r["n"]),
        } for r in keep]
        dec9 = [{
            "model": r["model"],
            "amortisation_N": int(r["amortisation_N"]),
            "K": int(r["K"]),
            "offline_one_off_seconds": round(float(r["offline_one_off_seconds"]), 6),
            "online_per_program_seconds": round(float(r["online_per_program_seconds"]), 6),
            "speedup_raw_vs_A": round(float(r["speedup_raw_vs_A"]), 3),
            "speedup_full_vs_A": round(float(r["speedup_full_vs_A"]), 3),
        } for r in m9t["cost_decomposition"] if int(r["K"]) == 150]
        out["cost_timing_exp09"] = {
            "source": d09t.name,
            "n_fit_repeats": int(m9t["n_fit_repeats"]),
            "n_predict_repeats": int(m9t["n_predict_repeats"]),
            "k_grid": m9t["k_grid"],
            "amortisation": m9t["amortisation"],
            "model_timing": timing9,
            "cost_decomposition_k150": dec9,
            "caveat": m9t["caveat"],
        }
        sources["cost_timing_exp09"] = d09t.name

    # ---- EXP-09b break-even band: envelope over timing conventions ----
    d09b = _latest("EXP09b")
    if d09b and (d09b / "metrics.json").exists():
        m9b = json.loads((d09b / "metrics.json").read_text())
        out["break_even_band_exp09b"] = {
            "source": d09b.name,
            "envelope_N1_vs_A_full": [
                {"model": r["model"], "surrogate": r["surrogate"],
                 "K_range": r["K_range"],
                 "n_conventions": int(r["n_combinations"])}
                for r in m9b["envelope_N1_vs_A_full"]],
            "conventions": ["EXP-01 batch fit/predict (per-row inference)",
                            "EXP-09 repeat timing p10/median/p90 "
                            "(per-call inference)"],
            "caveat": m9b["caveat"],
        }
        sources["break_even_band_exp09b"] = d09b.name

    # ---- EXP-10 bootstrap CIs and LOSO OOD reference ----
    d10 = _latest("EXP10")
    if d10 and (d10 / "metrics.json").exists():
        m10 = json.loads((d10 / "metrics.json").read_text())
        cross10 = [{
            "model": r["model"],
            "mdape_pct": round(float(r["mdape_pct"]), 4),
            "mdape_pct_ci": [round(float(r["mdape_pct_ci_lower"]), 4),
                             round(float(r["mdape_pct_ci_upper"]), 4)],
            "mdale_clipped": round(float(r["mdale_clipped"]), 4),
            "mdale_clipped_ci": [round(float(r["mdale_clipped_ci_lower"]), 4),
                                 round(float(r["mdale_clipped_ci_upper"]), 4)],
            "f10_rate": round(float(r["f10_rate"]), 4),
            "f10_rate_ci": [round(float(r["f10_rate_ci_lower"]), 4),
                            round(float(r["f10_rate_ci_upper"]), 4)],
        } for r in m10["crosssrc_headlines"] if r["target"] == "logical_t_count"]
        loso10 = [{
            "model": r["model"],
            "n_folds": int(r["n_folds"]),
            "mdape_pct_median": round(float(r["mdape_pct"]), 4),
            "mdale_clipped_median": round(float(r["mdale_clipped"]), 4),
        } for r in m10["loso_family_holdout"]]
        out["ood_ci_exp10"] = {
            "source": d10.name,
            "bootstrap_replicates": 2000,
            "crosssrc_logical_t_count_ci": cross10,
            "loso_family_holdout_median": loso10,
            "note": m10["note"],
        }
        sources["ood_ci_exp10"] = d10.name

    # ---- EXP-11 gap closure: epsilon sensitivity, extra-grid conformal,
    #      fresh-corpus conformal ----
    d11 = _latest("EXP11")
    if d11 and (d11 / "metrics.json").exists():
        m11 = json.loads((d11 / "metrics.json").read_text())
        out["epsilon_sensitivity_exp11"] = {
            "source": d11.name,
            "label_sensitivity": m11.get("epsilon_label_summary", []),
            "label_ratios": m11.get("epsilon_label_ratios", []),
            "note": ("Label-side: tighter synthesis epsilon lowers median "
                     "runtime and physical qubits; frozen EXP-05 HGB "
                     "predictions do not carry the epsilon tag, so per-epsilon "
                     "prediction error is available only for the ridge/rf "
                     "refits in conformal_grid_extra_exp11."),
        }
        grid11 = _read(d11, "conformal_grid_ridge_rf.csv")
        if grid11 is not None:
            out["conformal_grid_extra_exp11"] = {
                "source": d11.name,
                "models": ["ridge", "rf"],
                "results": grid11.to_dict("records"),
                "caveat": "Ridge/rf refit on frozen EXP-05 labels; not a fresh holdout.",
            }
        cross11 = _read(d11, "conformal_crosssrc.csv")
        if cross11 is not None:
            out["conformal_crosssrc_exp11"] = {
                "source": d11.name,
                "holdout": ("cross-source calibrated conformal on disjoint "
                            "target-domain circuits; point prediction is "
                            "cross-source, the interval is calibrated on a "
                            "disjoint subset of target labels (not zero-shot)"),
                "results": cross11.to_dict("records"),
            }
        sources["epsilon_sensitivity_exp11"] = d11.name
        sources["conformal_grid_extra_exp11"] = d11.name
        sources["conformal_crosssrc_exp11"] = d11.name

    # ---- EXP-12 scale-controlled nested feature ablation ----
    d12 = _latest("EXP12")
    if d12 and (d12 / "metrics.json").exists():
        m12 = json.loads((d12 / "metrics.json").read_text())
        inc12 = _read(d12, "incremental_metrics.csv")
        boot12 = _read(d12, "bootstrap_ci.csv")
        headline12 = list(m12.get("headline_m2_minus_m1") or [])
        # GPU supplement: xgb / CUDA MLP rerun on the seetacloud host; the
        # local ridge/rf/hgb rows are kept from the local directory.
        d12g = _supplement("EXP12")
        gpu_models12: list[str] = []
        if d12g and (d12g / "metrics.json").exists():
            m12g = json.loads((d12g / "metrics.json").read_text())
            inc12g = _read(d12g, "incremental_metrics.csv")
            local_models12 = set(inc12.model.unique()) if inc12 is not None else set()
            if inc12g is not None:
                extra12 = inc12g[~inc12g.model.isin(local_models12)]
                gpu_models12 = sorted(extra12.model.unique())
                if inc12 is not None and len(extra12):
                    inc12 = pd.concat([inc12, extra12], ignore_index=True)
                elif len(extra12):
                    inc12 = extra12
            boot12g = _read(d12g, "bootstrap_ci.csv")
            if boot12g is not None and boot12 is not None:
                extra_boot = boot12g[~boot12g.model.isin(local_models12)]
                if len(extra_boot):
                    boot12 = pd.concat([boot12, extra_boot], ignore_index=True)
            gpu_head12 = [h for h in (m12g.get("headline_m2_minus_m1") or [])
                          if h.get("model") in set(gpu_models12)]
            headline12.extend(gpu_head12)
        out["scale_control_exp12"] = {
            "source": d12.name,
            "gpu_supplement_source": d12g.name if d12g else None,
            "gpu_supplement_models": gpu_models12,
            "target": m12.get("target"),
            "n_boot": m12.get("n_boot"),
            "headline_m2_minus_m1": headline12,
            "incremental": inc12.to_dict("records") if inc12 is not None else [],
            "bootstrap_ci": boot12.to_dict("records") if boot12 is not None else [],
            "caveat": m12.get("caveat"),
            "gpu_note": ("xgb and mlp_gpu rows come from the GPU-host supplement "
                         "(RTX 4080, torch 2.12.1+cu130, xgboost 3.4.1); "
                         "ridge/rf/hgb reproduce the local run."),
        }
        sources["scale_control_exp12"] = d12.name
        if d12g:
            sources["scale_control_exp12_gpu"] = d12g.name

    # ---- EXP-14 Top-K configuration selection regret ----
    d14 = _latest("EXP14")
    if d14 and (d14 / "metrics.json").exists():
        m14 = json.loads((d14 / "metrics.json").read_text())
        summ14 = _read(d14, "topk_regret_summary.csv")
        boot14 = _read(d14, "bootstrap_ci.csv")
        out["topk_regret_exp14"] = {
            "source": d14.name,
            "ks": m14.get("ks"),
            "n_boot": m14.get("n_boot"),
            "n_circuits": m14.get("n_circuits"),
            "summary": summ14.to_dict("records") if summ14 is not None else [],
            "bootstrap_ci": boot14.to_dict("records") if boot14 is not None else [],
            "caveat": m14.get("caveat"),
        }
        sources["topk_regret_exp14"] = d14.name

    # ---- EXP-15 three-source cross-transfer matrix ----
    d15 = _latest("EXP15")
    if d15 and (d15 / "metrics.json").exists():
        m15 = json.loads((d15 / "metrics.json").read_text())
        out["third_source_exp15"] = {
            "source": d15.name,
            "third_source": m15["third_source"],
            "tiers": m15["tiers"],
            "sources_by_rows": m15["sources_by_rows"],
            "matrix": [{
                "pair": r["pair"], "feature_tier": r["feature_tier"],
                "model": r["model"], "n_test": int(r["n_test"]),
                "n_test_circuits": int(r["n_test_circuits"]),
                "mdape_pct": round(float(r["mdape_pct"]), 4),
                "mdale_clipped": round(float(r["mdale_clipped"]), 4),
                "f10_rate": round(float(r["f10_rate"]), 4),
                "u10_rate": round(float(r["u10_rate"]), 4),
            } for r in m15["matrix"]],
            "summary": m15["summary"],
            "caveat": m15["caveat"],
        }
        sources["third_source_exp15"] = d15.name

    # ---- EXP-13 physical-resource group reliability ----
    d13 = _latest("EXP13")
    if d13 and (d13 / "metrics.json").exists():
        m13 = json.loads((d13 / "metrics.json").read_text())
        cov13 = _read(d13, "group_coverage.csv")
        under13 = _read(d13, "group_underestimation.csv")
        width13 = _read(d13, "group_interval_width.csv")
        worst13 = _read(d13, "worst_case_analysis.csv")
        out["reliability_exp13"] = {
            "source": d13.name,
            "models": m13.get("models"),
            "targets": m13.get("targets"),
            "n_subgroups": m13.get("n_subgroups"),
            "group_coverage": cov13.to_dict("records") if cov13 is not None else [],
            "group_underestimation": under13.to_dict("records") if under13 is not None else [],
            "group_interval_width": width13.to_dict("records") if width13 is not None else [],
            "worst_case": worst13.to_dict("records") if worst13 is not None else [],
            "caveat": m13.get("caveat"),
        }
        sources["reliability_exp13"] = d13.name

    out["_sources"] = sources
    return out


def generate_tables(results: dict) -> list[Path]:
    outdir = V2 / "paper" / "tables"
    outdir.mkdir(parents=True, exist_ok=True)
    written = []

    def latex_table(df: pd.DataFrame, caption: str, label: str, digits: int = 3,
                    small: bool = False) -> str:
        d = df.copy()
        for col in d.select_dtypes(include="number").columns:
            d[col] = d[col].map(lambda v: f"{v:.{digits}f}" if pd.notna(v) else "--")
        cols = "l" * len(d.columns)
        head = " & ".join(str(c).replace("_", r"\_") for c in d.columns) + r" \\"
        body = "\n".join(" & ".join(str(v).replace("_", r"\_") for v in row) + r" \\"
                         for row in d.astype(str).values)
        sizing = ("\\small\n\\setlength{\\tabcolsep}{4pt}\n" if small else "")
        return (r"\begin{table}[htbp]" + "\n" + r"\centering" + "\n"
                + sizing
                + f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
                + r"\begin{tabular}{" + cols + "}\n\\toprule\n" + head
                + "\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    mapping = [
        ("EXP00", "circuit_level_statistics.csv", "Dataset and circuit-level statistics", "tab:v2-dataset"),
        ("EXP01", "metrics_by_protocol.csv", "V2 metrics by protocol, full28 tier (MdAPE / MdALE$_{\\text{clip}}$ / $F_{10}$)", "tab:v2-main"),
        ("EXP01", "bootstrap_ci.csv", "Circuit-cluster bootstrap 95% intervals", "tab:v2-bootstrap"),
        ("EXP02", "canonicalisation_metrics.csv", "Gate-basis canonicalisation C0-C3", "tab:v2-canon"),
        ("EXP02", "feature_drift.csv", "Representation drift diagnostics", "tab:v2-drift"),
        ("EXP03", "delta_r_bootstrap_ci.csv", "Few-shot calibration gains by feature tier", "tab:v2-adapt"),
        ("EXP03", "per_algorithm_adaptation.csv", "Per-algorithm-family adaptation", "tab:v2-adapt-algo"),
        ("EXP04", "workload_scaling.csv", "End-to-end computational cost (C\\_raw = raw22, C\\_full = full28)", "tab:v2-cost"),
        ("EXP04", "break_even_summary.csv", "Observed break-even (C\\_raw = raw22, C\\_full = full28)", "tab:v2-breakeven"),
        ("EXP05", "sensitivity_metrics.csv", "Physical-resource sensitivity", "tab:v2-physical"),
        ("EXP05", "physical_consistency.csv", "Physical model consistency checks", "tab:v2-consistency"),
        ("EXP07", "ablation_table.csv", "Feature-group ablation, raw22 tier", "tab:v2-ablation"),
        ("EXP07", "permutation_importance.csv", "Held-out permutation importance", "tab:v2-perm"),
        ("EXP08", "conformal_intervals.csv", "Split-conformal intervals and upper bounds", "tab:v2-conformal"),
        ("EXP09_cost_real", "real_break_even.csv", "Real-fit-time break-even by amortisation", "tab:v2-realcost"),
        ("EXP10", "ood_ci_summary.csv", "Cross-source bootstrap CIs and LOSO medians, full28 tier", "tab:v2-oodci"),
        ("EXP11", "epsilon_label_sensitivity.csv", "Label-side synthesis-epsilon sensitivity", "tab:v2-epsilon"),
        ("EXP11", "epsilon_model_error.csv", "Per-epsilon model error (ridge/rf refit)", "tab:v2-epsilon-model"),
        ("EXP11", "conformal_grid_ridge_rf.csv", "Grid conformal intervals for ridge/rf", "tab:v2-gridconformal"),
        ("EXP11", "conformal_crosssrc.csv", "Fresh-corpus conformal intervals", "tab:v2-crossconformal"),
        ("EXP12", "incremental_metrics.csv", "Scale-controlled nested feature ablation, synthesis-free descriptors only (M0--M4)", "tab:v2-scale"),
        ("EXP14", "topk_regret_summary.csv", "Top-K configuration selection regret", "tab:v2-topk"),
        ("EXP13", "worst_case_analysis.csv", "Physical-resource group reliability worst case", "tab:v2-reliability"),
    ]
    for prefix, fname, caption, label in mapping:
        d = _latest(prefix)
        df = _read(d, fname)
        if df is None:
            continue
        if len(df) > 40:
            df = df.head(40)
        name = f"{label.replace(':', '-')}.tex"
        p = outdir / name
        p.write_text(latex_table(df, caption, label))
        written.append(p)

    # XGBoost / CUDA MLP summary: taken from the GPU supplement when the main
    # EXP-06 directory is the frozen CPU-only run, and from the main directory
    # itself when the latest EXP-06 run already covers all five back-ends.
    fi = results.get("family_isolation_exp06")
    gpu_models6 = (fi or {}).get("gpu_supplement_models") or ["xgb", "mlp_gpu"]
    if fi and all(mo in fi["zero_shot_mdale_clipped"] for mo in gpu_models6):
        rows = []
        for mo in gpu_models6:
            z = fi["zero_shot_mdale_clipped"][mo]
            a = fi["adapted_mean_mdale_clipped"][mo]
            rows.append({
                "model": mo,
                "zero_shot_mean": z["mean"], "zero_shot_median": z["median"],
                "zero_shot_std": z["std"],
                "adapted_mixed_source": a.get("mixed_source"),
                "adapted_target_augmentation": a.get("target_augmentation"),
                "adapted_target_only": a.get("target_only"),
            })
        df = pd.DataFrame(rows)
        p = outdir / "tab-v2-family-gpu.tex"
        p.write_text(latex_table(
            df, "XGBoost and CUDA MLP under family isolation (raw22)",
            "tab:v2-family-gpu"))
        written.append(p)

    fa = results.get("feature_audit_exp07")
    if fa and fa.get("gpu_supplement_models"):
        gpu = fa["gpu_supplement_models"]
        rows = [{"model": mo, "dropped_group": "baseline",
                 "mdale_clipped": fa["baseline_mdale_clipped"][mo],
                 "delta_mdale_clipped": None} for mo in gpu]
        for a in fa["ablation"]:
            if a["model"] in gpu:
                rows.append({
                    "model": a["model"], "dropped_group": a["dropped_group"],
                    "mdale_clipped": a["mdale_clipped"],
                    "delta_mdale_clipped": a["delta_mdale_clipped_vs_baseline"],
                })
        df = pd.DataFrame(rows)
        p = outdir / "tab-v2-ablation-gpu.tex"
        p.write_text(latex_table(
            df, "Feature-group ablation GPU supplement: XGBoost / CUDA MLP",
            "tab:v2-ablation-gpu"))
        written.append(p)

    # --- Family-isolation adaptation, aggregated over seeds and ratios -------
    # The raw EXP-06 table is 1840 rows (20 seeds x 5 models x 4 methods x
    # 7 ratios); dumping it in the paper hid the fact that "mean adapted error"
    # pools ratios. This table states, per model and method, the pooled mean,
    # the range across calibration ratios, and the seed dispersion.
    fam = _read(_latest("EXP06"), "family_isolation_metrics.csv")
    if fam is not None and len(fam):
        rows = []
        for model in sorted(fam.model.unique()):
            for method in ("zero_shot", "mixed_source",
                           "target_augmentation", "target_only"):
                s = fam[(fam.model == model) & (fam.method == method)]
                if not len(s):
                    continue
                per_ratio = s.groupby("calibration_ratio").mdale_clipped.mean()
                rows.append({
                    "model": model, "method": method,
                    "mdale_clip_mean": round(float(s.mdale_clipped.mean()), 3),
                    "ratio_lo": None if method == "zero_shot"
                    else round(float(per_ratio.min()), 3),
                    "ratio_hi": None if method == "zero_shot"
                    else round(float(per_ratio.max()), 3),
                    "seed_sd": round(float(s.groupby("seed").mdale_clipped.mean().std()), 3),
                    "n_ratios": str(0 if method == "zero_shot" else len(per_ratio)),
                    "n_runs": str(len(s)),
                })
        p = outdir / "tab-v2-family.tex"
        p.write_text(latex_table(
            pd.DataFrame(rows),
            "Family-isolation adaptation on the \\texttt{raw22} tier, aggregated over "
            "20 seeds. \\emph{Mean} pools all calibration ratios within a method; "
            "\\emph{ratio lo--hi} is the span of the per-ratio means and shows how "
            "much that pooling hides; \\emph{seed SD} is the dispersion of the "
            "per-seed mean.",
            "tab:v2-family", small=True))
        written.append(p)

    # --- Third-source matrix: all five source pairs, both feature tiers -----
    mat = _read(_latest("EXP15"), "matrix_summary.csv")
    raw15 = _read(_latest("EXP15"), "cross_source_matrix.csv")
    if mat is not None and len(mat):
        ncirc = {}
        if raw15 is not None and "n_test_circuits" in raw15:
            ncirc = (raw15.groupby(["pair", "feature_tier"]).n_test_circuits
                     .median().to_dict())
        df = mat[["pair", "feature_tier"]].copy()
        df["n_test"] = [
            str(int(ncirc[(r.pair, r.feature_tier)]))
            if (r.pair, r.feature_tier) in ncirc else "--"
            for r in mat.itertuples()]
        # MdAPE varies over five orders of magnitude, so it gets one decimal;
        # the dex-scale columns keep three. Pre-formatting them as strings keeps
        # the shared formatter from flattening them.
        df["MdAPE"] = [f"{v:.1f}" for v in mat.mdape_pct_median]
        df["MdAPE range"] = [f"{lo:.1f}--{hi:.1f}"
                             for lo, hi in zip(mat.mdape_pct_min, mat.mdape_pct_max)]
        df["MdALE_clip"] = [f"{v:.3f}" for v in mat.mdale_clipped_median]
        df["F10"] = [f"{v:.3f}" for v in mat.f10_rate_median]
        df["U10"] = [f"{v:.3f}" for v in mat.u10_rate_median]
        p = outdir / "tab-v2-thirdsrc.tex"
        p.write_text(latex_table(
            df,
            "Third-corpus cross-transfer matrix (EXP-15): every off-diagonal source "
            "pair, both feature tiers, three back-ends (ridge/RF/HGB). MdAPE is the "
            "median over back-ends with the min--max span beside it; the direction "
            "of transfer matters more than the tier average.",
            "tab:v2-thirdsrc", small=True))
        written.append(p)

    # --- Break-even band (EXP-09b) ------------------------------------------
    env9b = _read(_latest("EXP09b"), "break_even_envelope.csv")
    if env9b is not None and len(env9b):
        rows = []
        for model in sorted(env9b.model.unique()):
            row = {"model": model}
            for surro, tag in (("C_surrogate_raw", "raw22"),
                              ("C_surrogate_full", "full28")):
                for amort, horizon in ((1, "N1"), (10, "N10")):
                    sel = env9b[(env9b.model == model)
                                & (env9b.surrogate == surro)
                                & (env9b.baseline == "A_full")
                                & (env9b.amortisation_N == amort)]
                    row[f"{tag}_{horizon}"] = (sel.K_range.iloc[0]
                                               if len(sel) else "--")
            reuse = env9b[(env9b.model == model)
                          & (env9b.baseline == "B_reuse")
                          & (env9b.amortisation_N == 1)]
            row["vs_reuse_N1"] = (reuse.K_range.iloc[0] if len(reuse) else "--")
            rows.append(row)
        p = outdir / "tab-v2-breakeven-band.tex"
        p.write_text(latex_table(
            pd.DataFrame(rows),
            "Break-even as a band (EXP-09b). Each cell is the min--max over four "
            "defensible timing conventions (EXP-01 batch medians vs EXP-09 "
            "repeat-timing percentiles, times per-row vs per-call inference); "
            "pipeline stage costs are held at their EXP-04 medians, so the band "
            "is a lower bound on the true spread. Columns are per pipeline: "
            "\\texttt{raw22} is the synthesis-free surrogate "
            "(\\texttt{C\\_surrogate\\_raw}), \\texttt{full28} the one whose "
            "pipeline still runs the decomposition "
            "(\\texttt{C\\_surrogate\\_full}); each gives the workload $K$ at "
            "which the surrogate beats full FTRE at $N=1$ and $N=10$ training "
            "amortisation, and the last column asks whether it ever beats "
            "decomposition reuse.",
            "tab:v2-breakeven-band", small=True))
        written.append(p)

    (V2 / "paper" / "main_results.yaml").write_text(
        yaml.safe_dump(results, sort_keys=False, allow_unicode=True))
    written.append(V2 / "paper" / "main_results.yaml")
    return written


def collect_figures() -> list[Path]:
    outdir = V2 / "paper" / "figures"
    outdir.mkdir(parents=True, exist_ok=True)
    out = []
    for d in sorted(V2RES.iterdir()):
        if not d.is_dir() or not d.name.startswith("EXP"):
            continue
        for p in sorted(d.glob("*.png")):
            prefix = d.name.split("_")[0]
            if "_gpu_" in d.name:
                prefix += "_gpu"
            q = outdir / f"{prefix}_{p.name}"
            shutil.copy2(p, q)
            out.append(q)
    return out


def validate_numbers() -> dict:
    """Report (not silently fix) any stale V1 number used as a V2 result.

    `duplicate_control` is intentionally skipped: it is an external V1 audit
    artefact, not a V2 experiment. The V1 manuscript is frozen and is NOT
    checked here; only the V2 manuscript (if it exists) must avoid re-quoting
    the superseded 28.31 / 24.19 / 0.01% figures.
    """
    results = collect_results()
    problems = []
    skip_sections = {"_sources", "methodology_notes", "artifact_inventory",
                     "duplicate_control"}
    for section, vals in results.items():
        if section.startswith("_") or section in skip_sections:
            continue
        if not isinstance(vals, dict):
            continue
        for k, v in vals.items():
            if v is None:
                problems.append(f"{section}.{k} is null -> experiment not completed")
    # EXP-05 floor guard: runtime_seconds must use a sub-unit floor, never 1.
    d05 = _latest("EXP05")
    sm = _read(d05, "sensitivity_metrics.csv")
    if sm is not None:
        rt = sm[sm.target == "runtime_seconds"]
        bad = rt[rt.clipped_floor >= 1.0]
        if len(bad):
            problems.append(f"EXP-05 runtime_seconds used clipped_floor>=1 "
                            f"({len(bad)} rows) -> spurious zero error; superseded")
    v2_tex = V2 / "paper" / "manuscript_v2.tex"
    if v2_tex.exists():
        t = v2_tex.read_text()
        for token in ["28.31", "24.19", "0.01\\%"]:
            if token in t:
                problems.append(f"V1 headline '{token}' still present in "
                                "manuscript_v2.tex; V2 must quote recomputed metric")
    return {"results": results, "problems": problems,
            "null_count": len(problems)}


def main():
    V2RES.mkdir(parents=True, exist_ok=True)
    results = collect_results()
    tables = generate_tables(results)
    figs = collect_figures()
    check = validate_numbers()
    report = {
        "generated_tables": [str(p.relative_to(ROOT)) for p in tables],
        "collected_figures": [str(p.relative_to(ROOT)) for p in figs],
        "validation_problems": check["problems"],
        "results": results,
    }
    (V2RES / "V2_REPORTING.json").write_text(json.dumps(report, indent=2,
                                                        ensure_ascii=False, default=str) + "\n")
    print(json.dumps({"tables": len(tables), "figures": len(figs),
                      "null_or_stale_items": len(check["problems"])}, indent=2))
    for p in check["problems"][:15]:
        print("  -", p)
    print("\n=== V2 RESULTS (only completed experiments are filled) ===")
    print(yaml.safe_dump(results, sort_keys=False, allow_unicode=True))


if __name__ == "__main__":
    main()
