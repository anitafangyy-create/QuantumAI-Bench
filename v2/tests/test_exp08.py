"""EXP-08 group-conformal supplement: five back-ends on the frozen partition."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.common import V2RES

SUPP = V2RES / "EXP08_conformal_gpu_v2_20261125"
FROZEN = V2RES / "EXP08_conformal_v2_20261125"

MODELS = ["ridge", "rf", "hgb", "xgb", "mlp_gpu"]


def _read(path: Path, name: str) -> pd.DataFrame:
    f = path / name
    return pd.read_csv(f) if f.exists() else None


def test_supplement_present_with_five_backends():
    if not SUPP.exists():
        import pytest
        pytest.skip("EXP-08 GPU supplement not present")
    g = _read(SUPP, "conformal_intervals.csv")
    assert g is not None
    assert sorted(g.model.unique()) == sorted(MODELS)
    # 5 models x 2 tiers x 2 splits x 2 targets = 40 groups.
    assert len(g) == 40
    assert g["coverage"].between(0.90, 1.0).all()


def test_supplement_hgb_reproduces_frozen():
    if not (SUPP.exists() and FROZEN.exists()):
        import pytest
        pytest.skip("EXP-08 frozen or supplement not present")
    f = _read(FROZEN, "conformal_intervals.csv")
    g = _read(SUPP, "conformal_intervals.csv")
    m = f.merge(g[g.model == "hgb"],
                on=["feature_tier", "split", "target"],
                suffixes=("_f", "_g"))
    assert len(m) == len(f)
    for col in ["coverage", "circuit_coverage",
                "median_interval_width_dex", "worst_group_coverage"]:
        assert (m[col + "_f"] - m[col + "_g"]).abs().max() < 1e-12
