"""Metric finiteness and unified feature-tier definitions (P0-4)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import metrics as M
from src.common import (CONFIG_FEATURES, RAW_FEATURES, POST_DECOMP_FEATURES,
                        feature_tier_columns, get_feature_columns)


def test_all_metrics_finite_with_zero_predictions():
    y = np.array([1.0, 10.0, 0.0, 5.0])
    h = np.array([0.0, 8.0, 0.0, 50.0])
    out = M.all_metrics(y, h, clipped_floor=1.0)
    for key in ("mdape_pct", "mdale_clipped", "f10_rate", "u10_rate",
                "zero_prediction_rate", "positive_target_coverage"):
        assert np.isfinite(out[key]), key


def test_feature_tier_counts():
    raw = feature_tier_columns("raw22")
    full = feature_tier_columns("full28")
    assert len(RAW_FEATURES) == 22
    assert len(POST_DECOMP_FEATURES) == 6
    assert len(CONFIG_FEATURES) == 3
    assert len(raw) == 22 + 3
    assert len(full) == 28 + 3
    assert set(POST_DECOMP_FEATURES).isdisjoint(RAW_FEATURES)


def test_get_feature_columns_present_only():
    df = pd.DataFrame({c: [1.0] for c in RAW_FEATURES[:5]})
    cols = get_feature_columns("raw22", df)
    assert set(cols) <= set(RAW_FEATURES + CONFIG_FEATURES)
    assert all(c in df.columns for c in cols)
