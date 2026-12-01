"""Frozen headline numbers and YAML/JSON ledger consistency (P0-5 / Gate 3)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.common import V2RES, ROOT

EXP01 = V2RES / "EXP01_metric_audit_v2_20261110"
YAML = ROOT / "v2" / "paper" / "main_results.yaml"
JSON = V2RES / "V2_REPORTING.json"


@pytest.mark.skipif(not (EXP01 / "metrics_by_protocol.csv").exists(),
                    reason="frozen EXP01 results not present")
def test_frozen_crosssrc_headlines():
    m = pd.read_csv(EXP01 / "metrics_by_protocol.csv")
    cs = m[(m.protocol == "crosssrc") & (m.target == "logical_t_count")]
    rf = cs[cs.model == "rf"].iloc[0]
    hgb = cs[cs.model == "hgb"].iloc[0]
    assert abs(rf.mdape_pct - 74.2001) < 0.01
    assert abs(hgb.mdape_pct - 42.7026) < 0.01


@pytest.mark.skipif(not (YAML.exists() and JSON.exists()),
                    reason="ledger files not present")
def test_yaml_json_ledger_agree():
    y = yaml.safe_load(YAML.read_text())
    j = json.loads(JSON.read_text())
    assert y is not None and j is not None
    # Top-level scalar/leaf values must agree where both are present.
    for k, v in y.items():
        if isinstance(v, (int, float, str)) and k in j:
            assert j[k] == v
