"""EXP-14 Top-K selection regret unit checks."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

EXP14 = Path(__file__).resolve().parents[1] / "experiments" / "exp14_topk_regret.py"
spec = importlib.util.spec_from_file_location("exp14", EXP14)
exp14 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp14)


def _frame(y_true, y_pred):
    return pd.DataFrame({"circuit_id": ["c1"] * len(y_true),
                         "y_true": y_true, "y_pred": y_pred})


def test_perfect_ranking_has_zero_regret():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    rec = exp14.circuit_records(_frame(y, y), "physical_qubits")
    assert rec["hit1"] is True
    for k in exp14.KS:
        if k <= len(y):
            assert rec[f"overlap_{k}"] == 1.0
            assert rec[f"excess_{k}"] == 0.0
    assert rec["spearman_within_circuit"] == 1.0


def test_reversed_ranking_misses_top1():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    rec = exp14.circuit_records(_frame(y, y[::-1]), "physical_qubits")
    assert rec["hit1"] is False
    assert rec["overlap_1"] == 0.0
    assert rec["excess_1"] > 0.0


def test_overlap_and_ratio_formula():
    # Oracle order: 0,1,2,3,4. Model order: 0,3,2,1,4.
    # Top-3: oracle {0,1,2}, model {0,3,2} -> overlap 2/3.
    y_true = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
    y_pred = np.array([2.0, 8.0, 6.0, 4.0, 10.0])
    rec = exp14.circuit_records(_frame(y_true, y_pred), "physical_qubits")
    assert rec["hit1"] is True
    assert rec["overlap_3"] == 2.0 / 3.0
    selected = (2.0 + 8.0 + 6.0) / 3.0
    oracle = (2.0 + 4.0 + 6.0) / 3.0
    assert abs(rec["ratio_3"] - selected / oracle) < 1e-12
    assert abs(rec["excess_3"] - (selected / oracle - 1.0)) < 1e-12


def test_short_group_skips_large_k():
    y = np.array([1.0, 2.0])
    rec = exp14.circuit_records(_frame(y, y), "physical_qubits")
    assert np.isnan(rec["overlap_5"])
    assert np.isnan(rec["excess_5"])


def test_read_preds_parquet_and_csv_equivalent(tmp_path):
    df = pd.DataFrame({"circuit_id": ["c1", "c2"], "model": ["ridge", "xgb"],
                       "y_pred": [0.1, 0.2], "y_true": [1.0, 2.0]})
    csv_p = tmp_path / "supplement_predictions.csv"
    pq_p = tmp_path / "supplement_predictions.parquet"
    df.to_csv(csv_p, index=False)
    df.to_parquet(pq_p, index=False)
    assert exp14._read_preds(pq_p).equals(df)
    assert exp14._read_preds(csv_p).equals(df)


def test_latest_supplement_dir_prefers_newest_gpu_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(exp14, "V2RES", tmp_path)
    old = tmp_path / "EXP05_sensitivity_gpu_v2_20261124"
    new = tmp_path / "EXP05_sensitivity_gpu_v2_20261125"
    old.mkdir()
    new.mkdir()
    (new / "supplement_predictions.parquet").touch()
    (old / "supplement_predictions.csv").touch()
    assert exp14.latest_supplement_dir() == new

    (new / "supplement_predictions.parquet").unlink()
    assert exp14.latest_supplement_dir() == old

    for d in (old, new):
        for p in list(d.iterdir()):
            p.unlink()
    assert exp14.latest_supplement_dir() is None
