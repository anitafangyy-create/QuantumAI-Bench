"""Cluster bootstrap: circuit- and family-level, finite CIs (P0-2)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import metrics as M


def _frame(n=240, seed=0):
    rng = np.random.default_rng(seed)
    fams = [f"fam{i}" for i in range(6)]
    rows = []
    for i in range(n):
        fam = fams[i % 6]
        y = rng.uniform(1, 100)
        h = y * rng.uniform(0.7, 1.3)
        rows.append({"circuit_id": f"c{i}", "family_coarse": fam,
                      "y_true": y, "y_pred": h})
    return pd.DataFrame(rows)


def test_circuit_bootstrap_finite():
    lo, med, hi = M.cluster_bootstrap(
        _frame(), lambda d: M.mdale_clipped(d.y_true, d.y_pred),
        n_boot=50, seed=1, cluster_col="circuit_id")
    assert np.isfinite([lo, med, hi]).all()
    assert lo <= med <= hi


def test_family_bootstrap_finite():
    lo, med, hi = M.cluster_bootstrap(
        _frame(), lambda d: M.mdape(d.y_true, d.y_pred),
        n_boot=50, seed=1, cluster_col="family_coarse")
    assert np.isfinite([lo, med, hi]).all()
    assert lo <= med <= hi
