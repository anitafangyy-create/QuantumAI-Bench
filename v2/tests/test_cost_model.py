"""EXP-09 break-even direction, separated per surrogate (P0-3)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments import exp09_cost_real as E

STAGE = {"parse_time": 0.01, "transpile_time": 0.02, "raw_feature_time": 0.01,
         "decompose_time": 0.1, "accounting_time": 0.05, "inference_time": 0.05,
         "model_training_time": 1.0}


def test_break_even_first_valid_k_and_direction():
    Ks = list(range(1, 151))
    train, infer, amort = 5.0, 0.001, 10
    for baseline in ("A_full", "B_reuse"):
        for surrogate in ("C_surrogate_raw", "C_surrogate_full"):
            be = E.break_even(Ks, STAGE, train, infer, amort, baseline, surrogate)
            if be is not None:
                t = E.pipeline_times(be, STAGE, train, infer, amort)
                assert t[surrogate] < t[baseline]
                # no earlier K already crossed for this surrogate
                earlier = E.pipeline_times(be - 1, STAGE, train, infer, amort)
                assert earlier[surrogate] >= earlier[baseline]
            else:
                t = E.pipeline_times(Ks[-1], STAGE, train, infer, amort)
                assert t[surrogate] >= t[baseline]


def test_pipeline_components_separated():
    t = E.pipeline_times(10, STAGE, train=2.0, infer=0.01, amort=1)
    assert set(t) == {"A_full", "B_reuse", "C_surrogate_raw", "C_surrogate_full"}
    # full surrogate adds decomposition cost over the raw surrogate
    assert t["C_surrogate_full"] >= t["C_surrogate_raw"]
