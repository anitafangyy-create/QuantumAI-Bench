"""EXP-13 physical-resource group reliability unit checks."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

EXP13 = Path(__file__).resolve().parents[1] / "experiments" / "exp13_physical_reliability.py"
spec = importlib.util.spec_from_file_location("exp13", EXP13)
exp13 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp13)

V2RES = Path(__file__).resolve().parents[1] / "results"


def _frame():
    rows = []
    for cid, y in [("c1", 10.0), ("c2", 20.0)]:
        for p in (1e-4, 1e-3):
            rows.append({"circuit_id": cid, "y_true": y, "y_pred": y,
                         "physical_error_rate": p,
                         "logical_error_budget": 1e-6,
                         "factory_id": "baseline_15_patch"})
    return pd.DataFrame(rows)


def test_group_metrics_perfect_prediction_full_coverage():
    sub = _frame()
    lo = np.maximum(sub.y_pred.to_numpy() - 1.0, 0.0)
    hi = sub.y_pred.to_numpy() + 1.0
    rec = exp13.group_metrics(sub, lo, hi, floor=1.0)
    assert rec["coverage"] == 1.0
    assert rec["circuit_coverage"] == 1.0
    assert rec["point_u10"] == 0.0
    assert rec["upper_bound_u10"] == 0.0
    assert np.isfinite(rec["point_mdale_clipped"])


def test_group_dimensions_are_configuration_axes():
    assert exp13.GROUP_DIMS == ["physical_error_rate",
                                "logical_error_budget", "factory_id"]


def test_frozen_result_artifacts_when_present():
    dirs = sorted(V2RES.glob("EXP13_physical_reliability_v2_*"))
    if not dirs:
        return  # experiment not run in this environment
    d = dirs[-1]
    cov = pd.read_csv(d / "group_coverage.csv")
    worst = pd.read_csv(d / "worst_case_analysis.csv")
    assert len(worst) == 40  # 5 models x 2 targets x 2 tiers x 2 splits
    assert set(cov.dimension.unique()) == set(exp13.GROUP_DIMS)
    assert cov.coverage.between(0.0, 1.0).all()
    assert cov.circuit_coverage.between(0.0, 1.0).all()
    assert worst.worst_coverage.between(0.0, 1.0).all()
