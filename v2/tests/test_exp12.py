"""EXP-12 nested scale-controlled variants (P1-2)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

from src.common import CONFIG_FEATURES, RAW_FEATURES

EXP12 = Path(__file__).resolve().parents[1] / "experiments" / "exp12_scale_control.py"
spec = importlib.util.spec_from_file_location("exp12", EXP12)
exp12 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp12)


def test_variants_are_nested():
    variants = exp12.VARIANTS
    order = ["M0_qubits", "M1_scale", "M2_graph", "M3_gatetype", "M4_full_raw22"]
    for prev, nxt in zip(order, order[1:]):
        assert set(variants[prev]) <= set(variants[nxt]), (prev, nxt)


def test_m4_is_full_raw22_plus_config():
    m4 = set(exp12.VARIANTS["M4_full_raw22"])
    structural = m4 - set(CONFIG_FEATURES)
    assert structural == set(RAW_FEATURES)
    assert set(CONFIG_FEATURES) <= m4


def test_variant_groups_match_plan():
    v = exp12.VARIANTS
    assert v["M0_qubits"] == ["num_qubits"]
    assert set(v["M1_scale"]) - {"num_qubits"} == set(exp12.GATE_SCALE)
    assert set(exp12.GRAPH) <= set(v["M2_graph"])
    assert set(exp12.GATE_TYPE) <= set(v["M3_gatetype"])
