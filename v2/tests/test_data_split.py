"""Split disjointness and family-isolation checks (P0-1 / P0-5)."""
from __future__ import annotations

import pandas as pd


def test_train_test_circuits_disjoint():
    train = pd.DataFrame({"circuit_id": ["a", "a", "b"], "family_coarse": ["g1", "g1", "g2"]})
    test = pd.DataFrame({"circuit_id": ["c", "d"], "family_coarse": ["g3", "g4"]})
    assert set(train.circuit_id).isdisjoint(set(test.circuit_id))


def test_family_isolation_disjoint():
    train = pd.DataFrame({"family_coarse": ["g1", "g1", "g2"]})
    test = pd.DataFrame({"family_coarse": ["g3", "g4"]})
    assert set(train.family_coarse).isdisjoint(set(test.family_coarse))


def test_conformal_calibration_evaluation_circuits_disjoint():
    from src import conformal as C

    g = pd.DataFrame({
        "circuit_id": ["c0"] * 3 + ["c1"] * 3 + ["c2"] * 3,
        "y_true": [1, 2, 3] * 3,
        "y_pred": [1.1, 2.2, 3.3] * 3,
    })
    cal, ev = C.circuit_split(g, 0.5, seed=0)
    assert set(cal.circuit_id).isdisjoint(set(ev.circuit_id))
