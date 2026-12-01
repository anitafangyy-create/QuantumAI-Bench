"""Group-conformal unit checks (P0-1)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import conformal as C


def _frame(n_circuits=6, rows_per=3, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_circuits):
        for _ in range(rows_per):
            y = rng.uniform(1, 100)
            h = y * rng.uniform(0.8, 1.2)
            rows.append({"circuit_id": f"c{c}", "algorithm": f"fam{c % 2}",
                         "factory_id": f"f{c % 3}", "y_true": y, "y_pred": h})
    return pd.DataFrame(rows)


def test_circuit_split_disjoint():
    g = _frame()
    cal, ev = C.circuit_split(g, 0.5, seed=1)
    assert set(cal.circuit_id).isdisjoint(set(ev.circuit_id))
    assert len(cal) + len(ev) == len(g)


def test_group_nonconformity_one_score_per_circuit():
    g = _frame()
    scores = C.group_nonconformity(g)
    assert len(scores) == g.circuit_id.nunique()
    assert np.all(np.isfinite(scores.to_numpy()))


def test_quantile_finite_and_inf_when_rank_exceeds_n():
    scores = np.linspace(0.1, 0.3, 20)
    q = C.conformal_quantile(scores, alpha=0.10)
    assert np.isfinite(q)
    # n=1, tiny alpha -> rank = ceil((1+1)(1-alpha)) > n, valid threshold is inf
    assert C.conformal_quantile(np.array([0.5]), alpha=1e-9) == float("inf")


def test_interval_monotonic_and_nonnegative():
    lo, hi = C.conformal_interval(np.array([1.0, 10.0, 0.0]), q=0.2)
    assert np.all(hi >= lo)
    assert np.all(lo >= 0) and np.all(hi >= 0)


def test_evaluate_bounds_and_simultaneous_coverage():
    g = _frame(n_circuits=30)
    cal, ev = C.circuit_split(g, 0.5, seed=2)
    q = C.conformal_quantile(C.group_nonconformity(cal).to_numpy(), 0.10)
    lo, hi = C.conformal_interval(ev.y_pred.to_numpy(), q)
    rec = C.evaluate(ev, lo, hi, floor=1.0, worst_col="algorithm")
    assert 0.0 <= rec["coverage"] <= 1.0
    assert 0.0 <= rec["circuit_coverage"] <= 1.0
    assert 0.0 <= rec["worst_group_coverage"] <= 1.0
    assert np.isfinite(rec["median_interval_width_dex"])
    assert rec["n_eval_circuits"] == ev.circuit_id.nunique()
