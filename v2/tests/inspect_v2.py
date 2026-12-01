"""Collect the numbers needed for the V2.0 progress report from real outputs.

Reads only completed experiment artefacts; never invents or carries over a V1
number. Writes v2/results/V2_SUMMARY.json and prints a compact digest.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "v2")
from src.common import ROOT, V2RES  # noqa: E402


def latest(prefix: str) -> Path | None:
    ds = sorted(d for d in V2RES.iterdir()
                if d.is_dir() and d.name.startswith(prefix))
    return ds[-1] if ds else None


def read(d: Path | None, name: str):
    if d is None:
        return None
    p = d / name
    return pd.read_csv(p) if p.exists() else None


def mjson(d: Path | None) -> dict:
    if d is None or not (d / "metrics.json").exists():
        return {}
    return json.loads((d / "metrics.json").read_text())


def main():
    out = {"sources": {}}
    for pre in ["EXP00", "EXP01", "EXP02", "EXP03", "EXP04", "EXP05"]:
        d = latest(pre)
        out["sources"][pre] = d.name if d else None

    d00 = latest("EXP00")
    m00 = mjson(d00)
    out["audit"] = {
        "v1_tables": m00.get("v1_tables", {}),
        "split": m00.get("split", {}),
        "physical_anomalies": m00.get("physical_anomalies", {}),
        "inventory": (len(read(d00, "artifact_inventory.csv"))
                      if read(d00, "artifact_inventory.csv") is not None else None),
    }

    d01 = latest("EXP01")
    mt = read(d01, "metrics_by_protocol.csv")
    if mt is not None:
        cs = mt[(mt.protocol == "crosssrc") & (mt.target == "logical_t_count")]
        cols = ["model", "mdape_pct", "mdale", "mdale_clipped", "f10_rate",
                "u10_rate", "positive_target_coverage"]
        out["exp01_crosssrc"] = cs[[c for c in cols if c in cs]].round(6).to_dict("records")
        boot = read(d01, "bootstrap_ci.csv")
        out["exp01_bootstrap"] = boot.round(6).to_dict("records") if boot is not None else None
        zero = read(d01, "zero_class_metrics.csv")
        if zero is not None:
            out["exp01_two_stage"] = (zero.groupby("strategy")
                                      [["zero_f1", "mdale_clipped", "f10_rate"]]
                                      .mean().round(6).to_dict("index"))

    d02 = latest("EXP02")
    g = read(d02, "canonicalisation_metrics.csv")
    if g is not None:
        cols = [c for c in ["variant", "model", "mdale", "mdale_clipped",
                            "mdape_pct", "f10_rate", "u10_rate",
                            "positive_target_coverage"] if c in g]
        out["exp02_groups"] = g[cols].round(6).to_dict("records")
        agg = g.groupby("variant").agg({
            "mdale": "mean", "f10_rate": "mean",
            "positive_target_coverage": "mean"})
        if "mdale_clipped" in g:
            agg["mdale_clipped"] = g.groupby("variant").mdale_clipped.mean()
        out["exp02_by_variant"] = agg.round(6).to_dict("index")
    dr = read(d02, "feature_drift.csv")
    if dr is not None and "ks_stat" in dr:
        out["exp02_top_ks"] = (dr.sort_values("ks_stat", ascending=False)
                               .groupby("variant").head(3)
                               [["variant", "feature", "ks_stat"]].round(4).to_dict("records"))
    sem = read(d02, "semantic_validation.csv")
    if sem is not None:
        out["exp02_semantic"] = {
            "rows": int(len(sem)),
            "by_method": sem.validation_method.value_counts().to_dict()
            if "validation_method" in sem else None,
            "passed": int((sem.validation_success == True).sum())
            if "validation_success" in sem else None,
        }
    log = read(d02, "canonicalisation_log.csv")
    if log is not None and "transpile_success" in log:
        out["exp02_transpile"] = {
            "rows": int(len(log)),
            "success": int((log.transpile_success == True).sum()),
            "mean_runtime_s": float(pd.to_numeric(
                log.get("transpile_runtime"), errors="coerce").mean()),
        }
    out["exp02_questions"] = mjson(d02).get("questions", {})

    d03 = latest("EXP03")
    ad = read(d03, "adaptation_metrics.csv")
    if ad is not None:
        metric = "mdale_clipped" if "mdale_clipped" in ad else "mdale"
        d = ad[ad.model == "hgb"] if "hgb" in ad.model.unique() else ad
        piv = d.pivot_table(index=["feature_tier", "calibration_ratio"],
                            columns="method", values=metric, aggfunc="mean")
        out["exp03_calibration_hgb"] = piv.reset_index().round(6).to_dict("records")
        out["exp03_n_runs"] = int(len(ad))
        out["exp03_tiers"] = mjson(d03).get("feature_tiers")
        out["exp03_interpretation"] = mjson(d03).get("interpretation_note")

    d04 = latest("EXP04")
    ws = read(d04, "workload_scaling.csv")
    if ws is not None:
        out["exp04_workload"] = ws.pivot_table(
            index="configuration_count", columns="pipeline",
            values="median_total_time").round(6).to_dict("index")
    be = read(d04, "break_even_summary.csv")
    if be is not None:
        out["exp04_break_even"] = be.astype(str).to_dict("records")
    m04 = mjson(d04)
    out["exp04_stage_times"] = m04.get("median_stage_times_s", {})
    out["exp04_coverage"] = m04.get("decomposition_coverage", {})
    out["exp04_caveat"] = m04.get("caveat", "")

    d05 = latest("EXP05")
    sm = read(d05, "sensitivity_metrics.csv")
    if sm is not None:
        cols = [c for c in ["feature_tier", "split", "target", "model",
                            "mdale", "mdale_clipped", "f10_rate", "u10_rate",
                            "spearman_mean", "kendall_tau_mean"] if c in sm]
        out["exp05_metrics"] = sm[cols].round(6).to_dict("records")
    cons = read(d05, "physical_consistency.csv")
    if cons is not None:
        out["exp05_consistency"] = cons.to_dict("records")
    m05 = mjson(d05)
    out["exp05_n_configs"] = m05.get("n_sensitivity_configs")
    out["exp05_tiers"] = m05.get("feature_tiers")

    path = V2RES / "V2_SUMMARY.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str) + "\n")
    print(json.dumps({
        "sources": out["sources"],
        "audit_split": out["audit"].get("split", {}),
        "exp02_by_variant": out.get("exp02_by_variant"),
        "exp02_semantic": out.get("exp02_semantic"),
        "exp02_transpile": out.get("exp02_transpile"),
        "exp03_n_runs": out.get("exp03_n_runs"),
        "exp03_tiers": out.get("exp03_tiers"),
        "exp04_stage_times": out.get("exp04_stage_times"),
        "exp04_break_even": out.get("exp04_break_even"),
        "exp05_n_configs": out.get("exp05_n_configs"),
    }, indent=2, ensure_ascii=False, default=str))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
