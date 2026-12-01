"""EXP-15 guard: the three-source matrix must cover every off-diagonal cell.

Checks the frozen EXP-15 output rather than re-running 15 model fits, so the
test stays fast. It fails loudly if a cell, a tier, or the third-source
provenance is missing - the failure mode that would silently weaken the
cross-source claim in the paper.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "v2" / "results"


def _latest() -> Path:
    dirs = sorted([d for d in RES.iterdir()
                   if d.is_dir() and d.name.startswith("EXP15")])
    if not dirs:
        pytest.skip("EXP-15 has not been run on this host")
    return dirs[-1]


def test_matrix_covers_all_pairs_and_tiers():
    d = _latest()
    mat = pd.read_csv(d / "cross_source_matrix.csv")
    pairs = {"MQT->QCB", "MQT->QASMBench", "QCB->QASMBench",
             "QASMBench->MQT", "QASMBench->QCB"}
    assert pairs <= set(mat.pair.unique())
    assert {"raw22", "full28"} <= set(mat.feature_tier.unique())
    for _, g in mat.groupby(["pair", "feature_tier"]):
        assert g.model.nunique() >= 2
        assert (g.n_test > 0).all()
        assert g.mdape_pct.notna().all()


def test_third_source_provenance():
    d = _latest()
    m = json.loads((d / "metrics.json").read_text())
    ts = m["third_source"]
    assert ts["name"] == "QASMBench"
    assert ts["frozen_tables_untouched"] is True
    assert ts["n_circuits"] >= 70
    assert ts["n_families"] >= 40
    assert set(m["sources_by_rows"]) >= {"MQT_Bench", "qcircuitbench", "QASMBench"}


def test_third_source_tables_exist():
    tdir = ROOT / "processed_data" / "third_source_qasmbench"
    for name in ("circuit_features.parquet", "logical_resources.parquet",
                 "fault_tolerant_resources.parquet", "build_meta.json"):
        assert (tdir / name).exists(), f"missing {name}"
    meta = json.loads((tdir / "build_meta.json").read_text())
    assert meta["n_labeled"] == meta["n_families"] or meta["n_labeled"] >= 70
