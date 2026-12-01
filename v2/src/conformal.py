"""Group-conformal calibration shared by EXP-08 and EXP-11.

A circuit can carry several physical-parameter configurations, so the
independent calibration unit is the *circuit*, not the configuration row.
For each circuit we keep the maximum nonconformity over its configurations,
then take the finite-sample split-conformal quantile over those circuit-level
scores. The resulting interval gives simultaneous coverage for the whole
configuration grid of a new circuit, which is the relevant guarantee for
resource screening; it is consequently more conservative than row-wise
calibration.

Nonconformity is measured in log1p space, matching the target transform used
throughout the benchmark.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

Y_COL = "y_true"
PRED_COL = "y_pred"
GROUP_COL = "circuit_id"


def circuit_split(g: pd.DataFrame, cal_fraction: float, seed: int
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows by disjoint circuit_id groups."""
    rng = np.random.default_rng(seed)
    ids = np.asarray(g[GROUP_COL].unique()).tolist()
    rng.shuffle(ids)
    cut = int(len(ids) * cal_fraction)
    cal_ids, ev_ids = set(ids[:cut]), set(ids[cut:])
    return g[g[GROUP_COL].isin(cal_ids)].copy(), g[g[GROUP_COL].isin(ev_ids)].copy()


def group_nonconformity(df: pd.DataFrame, y_col: str = Y_COL,
                        pred_col: str = PRED_COL,
                        group_col: str = GROUP_COL) -> pd.Series:
    """Maximum log1p residual over the configurations of each circuit."""
    d = df[np.isfinite(df[y_col]) & np.isfinite(df[pred_col])].copy()
    d["_score"] = np.abs(
        np.log1p(np.maximum(d[y_col].to_numpy(dtype=float), 0.0))
        - np.log1p(np.maximum(d[pred_col].to_numpy(dtype=float), 0.0)))
    return d.groupby(group_col)["_score"].max()


def conformal_quantile(group_scores: np.ndarray, alpha: float) -> float:
    """Finite-sample split-conformal quantile.

    Rank ``ceil((n+1)(1-alpha))``; if it exceeds n the valid threshold is
    infinity (no finite interval at this coverage level with this sample).
    """
    scores = np.asarray(group_scores, dtype=float)
    n = len(scores)
    if n == 0:
        raise ValueError("no valid calibration circuits")
    rank = int(np.ceil((n + 1) * (1 - alpha)))
    if rank > n:
        return float("inf")
    return float(np.sort(scores)[rank - 1])


def conformal_interval(y_pred, q: float) -> tuple[np.ndarray, np.ndarray]:
    yp = np.maximum(np.asarray(y_pred, dtype=float), 0.0)
    lo = np.expm1(np.log1p(yp) - q)
    hi = np.expm1(np.log1p(yp) + q)
    return np.maximum(lo, 0.0), np.maximum(hi, 0.0)


def _group_coverage(ev: pd.DataFrame, covered: np.ndarray, group_col: str
                    ) -> tuple[float, float, str | None]:
    """Row coverage, simultaneous circuit-level coverage, worst-group coverage."""
    row_cov = float(np.mean(covered)) if len(covered) else float("nan")
    sim_rows = pd.DataFrame({group_col: ev[group_col].to_numpy(),
                             "_covered": covered})
    # Simultaneous: every positive-target configuration of the circuit is
    # inside the interval.
    sim = sim_rows.groupby(group_col)["_covered"].all()
    circuit_cov = float(sim.mean()) if len(sim) else float("nan")
    return row_cov, circuit_cov, None


def evaluate(ev: pd.DataFrame, lo: np.ndarray, hi: np.ndarray,
             floor: float, y_col: str = Y_COL,
             pred_col: str = PRED_COL, group_col: str = GROUP_COL,
             worst_col: str | None = None) -> dict:
    """Coverage, width and underestimation diagnostics for an evaluation frame.

    ``worst_col`` optionally names a grouping column (algorithm family, factory
    id, ...) used to report the worst-group empirical coverage.
    """
    y = ev[y_col].to_numpy(dtype=float)
    h = ev[pred_col].to_numpy(dtype=float)
    covered = (y >= lo) & (y <= hi)
    pos = y > 0

    row_cov, circuit_cov, _ = _group_coverage(ev, covered, group_col)

    worst_group_cov = float("nan")
    worst_group_label: str | None = None
    if worst_col and worst_col in ev.columns:
        grp = pd.DataFrame({worst_col: ev[worst_col].to_numpy(),
                             "_covered": covered}).groupby(worst_col)["_covered"].mean()
        worst_group_label = str(grp.idxmin())
        worst_group_cov = float(grp.min())

    width_dex = np.log10(np.maximum(hi[pos], floor)
                         / np.maximum(lo[pos], floor)) if pos.any() else np.array([])
    upper_mult = (np.maximum(hi[pos], floor)
                  / np.maximum(y[pos], floor)) if pos.any() else np.array([])
    return {
        "n_eval_circuits": int(ev[group_col].nunique()),
        "n_eval_rows": int(len(ev)),
        "coverage": row_cov,
        "circuit_coverage": circuit_cov,
        "worst_group": worst_group_label,
        "worst_group_coverage": worst_group_cov,
        "median_interval_width_dex": (float(np.median(width_dex))
                                       if len(width_dex) else float("nan")),
        "p90_interval_width_dex": (float(np.quantile(width_dex, 0.9))
                                   if len(width_dex) else float("nan")),
        "point_u10": float(np.mean(h[pos] < y[pos] / 10)) if pos.any() else float("nan"),
        "upper_bound_u10": float(np.mean(hi[pos] < y[pos] / 10)) if pos.any() else float("nan"),
        "median_upper_to_true": float(np.median(upper_mult)) if len(upper_mult) else float("nan"),
        "p90_upper_to_true": float(np.quantile(upper_mult, 0.9)) if len(upper_mult) else float("nan"),
        "upper_bound_mdale_clipped": float(
            np.median(np.abs(np.log10(np.maximum(hi[pos], floor))
                             - np.log10(np.maximum(y[pos], floor)))))
            if pos.any() else float("nan"),
    }
