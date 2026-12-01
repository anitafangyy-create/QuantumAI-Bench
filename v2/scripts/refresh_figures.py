"""Regenerate derived figures from frozen EXP-01/EXP-04 CSVs without refitting.

Run:
  QAIB_ROOT=<repo> PYTHONPATH=v2 .venv/bin/python v2/scripts/refresh_figures.py

Reads the frozen metrics/cost tables in v2/results/ and rewrites the PNGs in
their result directories; figures are then mirrored to v2/paper/figures by
src.reporting.collect_figures(). No model is refit and no frozen metric is
changed.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

QAIB_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(QAIB_ROOT / "v2"))

from src.common import V2RES  # noqa: E402


def _latest(prefix: str) -> Path:
    return sorted(p for p in V2RES.iterdir() if p.name.startswith(prefix))[-1]


def refresh_exp01():
    d = _latest("EXP01")
    mt = pd.read_csv(d / "metrics_by_protocol.csv")
    from experiments.exp01_metrics import figures  # noqa: WPS433

    stub = SimpleNamespace(dir=d)
    figures(mt, pd.DataFrame(), stub)
    print(f"EXP01 figure -> {d / 'metric_comparison.png'}")


def refresh_exp04():
    d = _latest("EXP04")
    s = pd.read_csv(d / "workload_scaling.csv")
    from experiments.exp04_cost import figures  # noqa: WPS433

    stub = SimpleNamespace(dir=d)
    figures(s, pd.DataFrame(), stub)
    print(f"EXP04 figure -> {d / 'speedup_vs_workload.png'}")


if __name__ == "__main__":
    refresh_exp01()
    refresh_exp04()
