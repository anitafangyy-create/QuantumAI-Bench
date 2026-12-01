"""EXP-00 audit primitives (read-only with respect to V1 artefacts)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .common import (EVAL, EXTERNAL_SOURCE, PROC, RAW, ROOT, V2, CIRCUITS,
                     load_v1, merge_v1, rebase, sha256_file)

SCIENTIFIC_GLOBS = [
    "README.md", "requirements.txt", "LICENSE", "NOTICE", ".gitignore",
    "scripts/*.py", "scripts/*.sh", "docs/*.md", "paper/*.tex", "paper/*.bib",
    "paper/*.md", "processed_data/*.parquet", "processed_data/*.json",
    "results/evaluation/*.csv", "results/evaluation/*.json",
    "results/figures/*.png", "results/figures/*.pdf",
    "reproducibility/*",
]


def artifact_inventory() -> pd.DataFrame:
    """V1 -> V2 file-level migration inventory (A reuse / B fix / C extend / D new / E drop)."""
    rows = []
    seen = set()
    for pattern in SCIENTIFIC_GLOBS:
        for p in sorted(ROOT.glob(pattern)):
            if not p.is_file() or p in seen:
                continue
            seen.add(p)
            rel = str(p.relative_to(ROOT))
            name = p.name
            if name.startswith("_") or "_timing." in name:
                kind, action, note = "intermediate/timing", "E", "excluded from MANIFEST by V1 fix"
            elif rel.startswith("scripts/"):
                kind, action, note = "code", "A", "V1 script reused unchanged"
            elif rel.startswith("processed_data/") or rel.startswith("raw_data/"):
                kind, action, note = "data", "A", "frozen V1 data; version by sha256"
            elif rel.startswith("results/evaluation/"):
                kind, action, note = "result table", "B", "recompute with V2 metrics in EXP-01"
            elif rel.startswith("results/figures/"):
                kind, action, note = "figure", "C", "regenerate from V2 result tables"
            elif rel.startswith("paper/"):
                kind, action, note = "manuscript", "C", "V2 numbers injected by reporting module"
            elif rel.startswith("reproducibility/"):
                kind, action, note = "repro metadata", "B", "V1 manifest excludes runtime timings"
            elif rel.startswith("docs/"):
                kind, action, note = "documentation", "A", "V1 technical reports"
            else:
                kind, action, note = "project metadata", "A", ""
            ds_dep = "raw_data+processed_data" if rel.startswith(("scripts/", "results/", "paper/", "reproducibility/")) else ""
            rows.append({
                "artifact_id": "ART-" + hashlib.sha256(rel.encode()).hexdigest()[:10],
                "filename": rel, "artifact_type": kind,
                "version": sha256_file(p)[:12], "sha256": sha256_file(p),
                "dataset_dependency": ds_dep,
                "experiment_dependency": "EXP-00" if rel.startswith("results/") else "",
                "reusable": action, "status": "present", "notes": note,
                "bytes": p.stat().st_size,
            })
    return pd.DataFrame(rows)


def _split_overlap(df: pd.DataFrame, seed: int = 42) -> dict:
    """Reproduce V1 grouped split and test for circuit-level / hash-level leakage."""
    core = df[df["source"] != EXTERNAL_SOURCE]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
    tr_idx, te_idx = next(gss.split(core, groups=core["circuit_id"]))
    tr, te = core.iloc[tr_idx], core.iloc[te_idx]
    tr_ids, te_ids = set(tr.circuit_id), set(te.circuit_id)
    man = pd.read_parquet(RAW / "circuits_manifest.parquet")
    h = man.set_index("circuit_id")["qasm_sha256"].to_dict()
    tr_h = {h[i] for i in tr_ids if i in h}
    te_h = {h[i] for i in te_ids if i in h}
    shared_circuits = tr_h & te_h
    return {
        "seed": seed, "train_rows": int(len(tr)), "test_rows": int(len(te)),
        "train_circuits": len(tr_ids), "test_circuits": len(te_ids),
        "circuit_id_overlap": len(tr_ids & te_ids),
        "shared_hash_groups": len(shared_circuits),
        "test_circuits_with_train_hash": int(
            sum(1 for i in te_ids if h.get(i) in tr_h)),
        "circuit_grouping_ok": len(tr_ids & te_ids) == 0,
    }


def run_audit() -> dict:
    feat, lab, ft, man = load_v1()
    df = merge_v1(feat, lab, ft)

    # --- circuit identity -------------------------------------------------
    dup_ids = int(feat.circuit_id.duplicated().sum())
    man_dup = man[man.qasm_sha256.duplicated(keep=False)]
    duplicate_hashes = (man_dup.groupby("qasm_sha256")
                        .agg(n_rows=("circuit_id", "size"),
                             sources=("source", lambda s: "|".join(sorted(set(s)))),
                             algorithms=("algorithm", lambda s: "|".join(sorted(set(s)))[:120]),
                             circuit_ids=("circuit_id", lambda s: "|".join(list(s)[:6])))
                        .reset_index())
    qasm_paths = [rebase(p) for p in man.qasm_path]
    missing_files = [str(p) for p in qasm_paths if p is not None and not p.exists()]

    # split leakage
    split = _split_overlap(df)

    # --- logical label layer ----------------------------------------------
    per_circ = lab.groupby("circuit_id").agg(
        n_precision=("synthesis_epsilon", "nunique"),
        n_rows=("logical_t_count", "size"),
        n_zero_t=("logical_t_count", lambda s: int((s == 0).sum())),
        t_min=("logical_t_count", "min"), t_max=("logical_t_count", "max"))
    expected_n_precision = int(lab.synthesis_epsilon.nunique())
    logical_anomalies = per_circ[(per_circ.n_precision != expected_n_precision) |
                                 (per_circ.n_rows != expected_n_precision) |
                                 (per_circ.t_min < 0)].reset_index()
    # precision monotonicity: tighter epsilon should not reduce T-count
    mono = lab.sort_values(["circuit_id", "synthesis_epsilon"], ascending=[True, False])
    g = mono.groupby("circuit_id").logical_t_count
    violations = int((g.diff() < 0).sum())
    eps_levels = sorted(lab.synthesis_epsilon.unique().tolist())

    # --- physical layer ---------------------------------------------------
    cfg = ft[["physical_error_rate", "logical_error_budget"]].drop_duplicates()
    n_cfg = len(cfg)
    per_pair = ft.groupby(["circuit_id", "synthesis_epsilon"]).size()
    expected_phys_per_pair = n_cfg
    phys_bad = per_pair[per_pair != expected_phys_per_pair]
    numeric_cols = ["physical_qubits", "runtime_seconds", "code_distance", "rounds_total"]
    neg = int(sum((ft[c] < 0).sum() for c in numeric_cols if c in ft.columns))
    nonfinite = int(sum((~np.isfinite(pd.to_numeric(ft[c], errors="coerce"))).sum()
                        for c in numeric_cols if c in ft.columns))
    physical_grid_anomalies = pd.DataFrame({
        "check": ["rows_per_(circuit,epsilon)_mismatch", "negative_values", "nonfinite_values",
                  "infeasible_rows", "duplicate_sample_id"],
        "count": [int(len(phys_bad)), neg, nonfinite,
                  int((ft.status != "feasible").sum()), int(ft.sample_id.duplicated().sum())],
        "expected": [0, 0, 0, "reported", 0],
    })

    circuit_level = per_circ.reset_index().merge(
        feat[["circuit_id", "source", "algorithm", "num_qubits", "abstraction_level"]],
        on="circuit_id", how="left")
    circuit_level["n_physical_rows"] = circuit_level.circuit_id.map(
        ft.groupby("circuit_id").size()).fillna(0).astype(int)
    circuit_level["all_clifford"] = circuit_level.t_max == 0

    summary = {
        "v1_tables": {
            "circuit_features_rows": int(len(feat)),
            "circuit_features_unique_ids": int(feat.circuit_id.nunique()),
            "logical_rows": int(len(lab)), "fault_tolerant_rows": int(len(ft)),
            "manifest_rows": int(len(man)),
            "merged_feasible_rows": int(len(df)),
        },
        "identity": {
            "duplicate_circuit_ids_in_features": dup_ids,
            "algorithms_in_features": int(feat.algorithm.nunique()),
            "algorithms_in_logical": int(lab.algorithm.nunique()),
            "algorithm_nulls": int(feat.algorithm.isna().sum()),
            "duplicate_hash_rows": int(len(man_dup)),
            "duplicate_hash_groups": int(man_dup.qasm_sha256.nunique()),
            "duplicate_hash_excess_rows": int(man.qasm_sha256.duplicated().sum()),
            "duplicate_hash_sources": man_dup.source.value_counts().to_dict(),
            "qasm_files_missing_after_rebase": len(missing_files),
        },
        "label_layers": {
            "precision_levels": eps_levels,
            "expected_logical_rows_per_circuit": expected_n_precision,
            "logical_rows_check": int(len(lab)) == int(len(feat)) * expected_n_precision,
            "physical_configs_per_(p,budget)": n_cfg,
            "physical_error_rates": sorted(ft.physical_error_rate.unique().tolist()),
            "logical_error_budgets": sorted(ft.logical_error_budget.unique().tolist()),
            "physical_rows_check": int(len(ft)) == int(len(lab)) * n_cfg,
            "zero_t_label_rows": int((lab.logical_t_count == 0).sum()),
            "all_clifford_circuits": int(circuit_level.all_clifford.sum()),
            "precision_monotonicity_violations": violations,
            "logical_anomaly_rows": int(len(logical_anomalies)),
        },
        "split": split,
        "physical_anomalies": physical_grid_anomalies.set_index("check")["count"].to_dict(),
        "inventory_n_files": None,
    }
    tables = {
        "artifact_inventory.csv": artifact_inventory(),
        "duplicate_hashes.csv": duplicate_hashes,
        "split_overlap.csv": pd.DataFrame([split]),
        "logical_label_anomalies.csv": logical_anomalies,
        "physical_grid_anomalies.csv": physical_grid_anomalies,
        "circuit_level_statistics.csv": circuit_level,
    }
    summary["inventory_n_files"] = int(len(tables["artifact_inventory.csv"]))
    return {"summary": summary, "tables": tables,
            "missing_files": missing_files[:20]}
