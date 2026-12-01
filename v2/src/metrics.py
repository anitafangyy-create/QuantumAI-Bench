"""EXP-01 evaluation metrics.

V1 reported a single column called ``mdape_pct`` that was in fact
``100 * median(|log10(y_pred / y_true)|)`` clipped at 1e6. That is a
median absolute *log ratio*, not the traditional median absolute
percentage error. V2 splits it into three explicit quantities:

  MdAPE  = 100 * median(|y_pred - y_true| / y_true)      over y_true > 0
  MdALE  = median(|log10(y_pred) - log10(y_true)|)      over y_true > 0 & y_pred > 0
  F10    = fraction with y_pred/y_true > 10 or < 0.1     over y_true > 0

Zero predictions are never silently dropped: they are counted in
``zero_prediction_rate`` and ``positive_target_coverage``, and (because a
zero prediction is infinitely far from a positive target on a log scale)
they are counted as factor-of-10 failures in F10.

Because ``mdale`` excludes rows with a non-positive prediction, two models
with different zero-prediction rates are scored on different subsets. Use
``mdale_clipped`` together with ``f10_rate`` for any cross-model or
cross-variant verdict. Its ``floor`` MUST be set to the smallest meaningful
positive value of the target: 1 for integer counts (T-count, physical
qubits), but a sub-unit value for continuous targets. Applying floor=1 to
``runtime_seconds`` (O(1e-6) s) clips truth and prediction alike and
returns a spurious zero error. ``all_metrics`` therefore accepts
``clipped_floor`` and records it in the output. ``mdale_eps`` remains
available as an additional sensitivity check.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS_DEFAULT = 1e-9


def _validate(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_pred.shape}")
    if np.any(~np.isfinite(y_true)) or np.any(~np.isfinite(y_pred)):
        raise ValueError("non-finite values in y_true/y_pred are not silently dropped")
    if np.any(y_true < 0) or np.any(y_pred < 0):
        raise ValueError("negative resource values are invalid")
    return y_true, y_pred


def mdape(y_true, y_pred) -> float:
    """Traditional median absolute percentage error (percent)."""
    y_true, y_pred = _validate(y_true, y_pred)
    pos = y_true > 0
    if not pos.any():
        return float("nan")
    return float(100.0 * np.median(np.abs(y_pred[pos] - y_true[pos]) / y_true[pos]))


def mdale(y_true, y_pred) -> float:
    """Median absolute log10 error; only well defined for positive predictions."""
    y_true, y_pred = _validate(y_true, y_pred)
    both = (y_true > 0) & (y_pred > 0)
    if not both.any():
        return float("nan")
    return float(np.median(np.abs(np.log10(y_pred[both]) - np.log10(y_true[both]))))


def mdale_clipped(y_true, y_pred, floor: float = 1.0) -> float:
    """Unified-denominator MdALE for integer resource targets.

    ``mdale`` is only defined where both the target and the prediction are
    positive, so two models with different ``zero_prediction_rate`` are scored
    on different sample subsets and their MdALE values are NOT comparable.
    This variant keeps every positive-target sample in the denominator: a
    zero / sub-unit prediction is mapped to ``floor`` (the smallest physically
    meaningful positive resource for T-count and physical-qubit counts)
    instead of being dropped. Use ``mdale_eps`` for continuous targets such
    as runtime_seconds, where a floor of 1 would be inappropriate.
    """
    y_true, y_pred = _validate(y_true, y_pred)
    pos = y_true > 0
    if not pos.any():
        return float("nan")
    yt = np.maximum(y_true[pos], floor)
    yp = np.maximum(y_pred[pos], floor)
    return float(np.median(np.abs(np.log10(yp) - np.log10(yt))))


def mdale_eps(y_true, y_pred, eps: float = EPS_DEFAULT) -> float:
    """Epsilon-shifted variant, reported only as a sensitivity check."""
    y_true, y_pred = _validate(y_true, y_pred)
    pos = y_true > 0
    if not pos.any():
        return float("nan")
    return float(np.median(np.abs(np.log10(y_pred[pos] + eps) - np.log10(y_true[pos]))))


def factor_of_10_error_rate(y_true, y_pred) -> float:
    y_true, y_pred = _validate(y_true, y_pred)
    pos = y_true > 0
    if not pos.any():
        return float("nan")
    ratio = y_pred[pos] / y_true[pos]
    return float(np.mean((ratio > 10.0) | (ratio < 0.1)))


def underestimation_rate(y_true, y_pred, factor: float = 10.0) -> float:
    """U_10 = P(y_pred < y_true / 10), the safety-critical direction for FTRE."""
    y_true, y_pred = _validate(y_true, y_pred)
    pos = y_true > 0
    if not pos.any():
        return float("nan")
    return float(np.mean(y_pred[pos] < y_true[pos] / factor))


def zero_prediction_rate(y_pred) -> float:
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(y_pred <= 0)) if len(y_pred) else float("nan")


def positive_target_coverage(y_true, y_pred) -> float:
    y_true, y_pred = _validate(y_true, y_pred)
    pos = y_true > 0
    return float(np.mean(y_pred[pos] > 0)) if pos.any() else float("nan")


def zero_class_metrics(y_true, y_pred, threshold: float = 0.0) -> dict:
    """Precision/recall/F1 for the zero-T-count class, at a prediction cutoff."""
    y_true, y_pred = _validate(y_true, y_pred)
    actual = y_true == 0
    predicted = y_pred <= threshold
    tp = int(np.sum(actual & predicted))
    fp = int(np.sum(~actual & predicted))
    fn = int(np.sum(actual & ~predicted))
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec and rec and np.isfinite(prec + rec) else float("nan")
    return {"zero_tn": int(np.sum(~actual & ~predicted)), "zero_tp": tp,
            "zero_fp": fp, "zero_fn": fn,
            "zero_precision": prec, "zero_recall": rec, "zero_f1": f1}


def all_metrics(y_true, y_pred, eps: float = EPS_DEFAULT,
                clipped_floor: float = 1.0) -> dict:
    """All metrics for one prediction vector.

    ``clipped_floor`` is target-scale dependent. The default of 1 is the
    smallest physically meaningful positive value for *integer* resources
    (T-count, physical qubits). For continuous targets such as
    ``runtime_seconds`` (order 1e-6..1e-3 s) a floor of 1 would map both the
    truth and the prediction to 1 and produce a spurious zero error; callers
    must pass a sub-unit floor (e.g. 1e-9) and record it in the output.
    """
    y_true, y_pred = _validate(y_true, y_pred)
    out = {
        "n_samples": int(len(y_true)),
        "n_zero_target": int(np.sum(y_true == 0)),
        "n_positive_target": int(np.sum(y_true > 0)),
        "mdape_pct": mdape(y_true, y_pred),
        "mdale": mdale(y_true, y_pred),
        "mdale_clipped": mdale_clipped(y_true, y_pred, floor=clipped_floor),
        "clipped_floor": clipped_floor,
        "mdale_eps": mdale_eps(y_true, y_pred, eps),
        "f10_rate": factor_of_10_error_rate(y_true, y_pred),
        "u10_rate": underestimation_rate(y_true, y_pred),
        "zero_prediction_rate": zero_prediction_rate(y_pred),
        "positive_target_coverage": positive_target_coverage(y_true, y_pred),
        "v1_log_ratio_median_pct": 100.0 * float(np.median(
            np.abs(np.log10(np.maximum(y_pred[y_true > 0] / y_true[y_true > 0], 1e-300)))))
        if (y_true > 0).any() else float("nan"),
    }
    out.update(zero_class_metrics(y_true, y_pred))
    return out


def cluster_bootstrap(df: pd.DataFrame, metric_fn, n_boot: int = 2000,
                      seed: int = 42, cluster_col: str = "circuit_id") -> tuple[float, float, float]:
    """Cluster bootstrap: resample cluster ids with replacement.

    The cluster can be ``circuit_id`` (circuit-level uncertainty) or a coarse
    algorithm-family label (generalization to unseen families). A cluster
    drawn k times contributes k independent bootstrap clusters; the
    concatenated frame is never de-duplicated afterwards.
    """
    rng = np.random.default_rng(seed)
    ids = df[cluster_col].to_numpy()
    groups: dict[object, np.ndarray] = {}
    for cid, idx in pd.Series(np.arange(len(df))).groupby(ids).groups.items():
        groups[cid] = np.asarray(idx, dtype=int)
    keys = np.asarray(list(groups.keys()), dtype=object)
    estimates = []
    for _ in range(n_boot):
        sampled = rng.choice(keys, size=len(keys), replace=True)
        rows = np.concatenate([groups[c] for c in sampled])
        estimates.append(metric_fn(df.iloc[rows]))
    lo, med, hi = np.nanpercentile(estimates, [2.5, 50, 97.5])
    return float(lo), float(med), float(hi)


circuit_cluster_bootstrap = cluster_bootstrap


def bootstrap_for_metric(df: pd.DataFrame, metric_name: str, n_boot: int = 2000,
                         seed: int = 42, y_true_col: str = "y_true",
                         y_pred_col: str = "y_pred",
                         cluster_col: str = "circuit_id") -> tuple[float, float, float]:
    fn = {
        "mdale": mdale, "mdale_clipped": mdale_clipped,
        "mdape_pct": mdape, "f10_rate": factor_of_10_error_rate,
        "u10_rate": underestimation_rate,
    }[metric_name]

    def _m(sub: pd.DataFrame) -> float:
        return fn(sub[y_true_col].to_numpy(dtype=float),
                  sub[y_pred_col].to_numpy(dtype=float))

    return cluster_bootstrap(df, _m, n_boot=n_boot, seed=seed,
                             cluster_col=cluster_col)
