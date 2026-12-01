"""Unified model registry for V2.0.

Every experiment goes through ``fit_predict`` so that preprocessing, target
transform, clipping and device choice are identical across models.

Backend note: V1's ``xgb`` column was produced on macOS where xgboost cannot
load libomp, so V1 silently fell back to sklearn's HistGradientBoosting.
On this Linux/GPU host real XGBoost is available. To keep V2 numbers
comparable with the published V1 table we expose both explicitly:
  ``hgb``  = sklearn HistGradientBoosting (V1-compatible backend)
  ``xgb``  = genuine XGBoost (new WP5 strong baseline)
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception:
    XGBRegressor = None
    HAS_XGB = False


MODEL_NAMES = ["ridge", "rf", "hgb", "xgb", "mlp_gpu"]
CORE_MODELS = ["ridge", "rf", "hgb"]


@dataclass
class FitResult:
    y_pred_log: np.ndarray
    fit_seconds: float
    predict_seconds: float
    device: str


class TorchMLP:
    """Small MLP trained on CUDA when available; sklearn-like fit/predict."""

    def __init__(self, hidden=(128, 64), max_iter=400, lr=1e-3, seed=0,
                 device_override: str | None = None):
        self.hidden, self.max_iter, self.lr, self.seed = hidden, max_iter, lr, seed
        self.device_override = device_override
        self.device = None
        self.net = None
        self.mu = self.sd = None
        self.y_mu = self.y_sd = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        import torch
        torch.manual_seed(self.seed)
        self.device = self.device_override or (
            "cuda" if torch.cuda.is_available() else "cpu")
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        # Standardising the target is essential: log1p(T-count) spans ~0..20
        # and unnormalised Adam diverges on a single global batch.
        self.y_mu = float(np.mean(y))
        self.y_sd = float(np.std(y)) or 1.0
        y = (y - self.y_mu) / self.y_sd
        self.mu = np.nanmedian(X, axis=0)
        self.sd = np.nanstd(X, axis=0)
        self.sd[self.sd < 1e-8] = 1.0
        X = np.nan_to_num(np.clip((X - self.mu) / self.sd, -10, 10), nan=0.0)
        layers, dim = [], X.shape[1]
        for h in self.hidden:
            layers += [torch.nn.Linear(dim, h), torch.nn.ReLU()]
            dim = h
        layers += [torch.nn.Linear(dim, 1)]
        self.net = torch.nn.Sequential(*layers).to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        xt = torch.from_numpy(X).to(self.device)
        yt = torch.from_numpy(y).reshape(-1, 1).to(self.device)
        loss_fn = torch.nn.MSELoss()
        self.net.train()
        for _ in range(self.max_iter):
            opt.zero_grad()
            loss = loss_fn(self.net(xt), yt)
            loss.backward()
            opt.step()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        import torch
        X = np.asarray(X, dtype=np.float32)
        X = np.nan_to_num(np.clip((X - self.mu) / self.sd, -10, 10), nan=0.0)
        self.net.eval()
        with torch.no_grad():
            out = self.net(torch.from_numpy(X).to(self.device))
        return out.cpu().numpy().reshape(-1) * self.y_sd + self.y_mu


def torch_available() -> bool:
    import importlib.util
    return importlib.util.find_spec("torch") is not None


def available_models() -> list[str]:
    """Roster after dropping backends unavailable in the current environment."""
    out = ["ridge", "rf", "hgb"]
    if HAS_XGB:
        out.append("xgb")
    if torch_available():
        out.append("mlp_gpu")
    return out


def build_estimator(name: str, seed: int = 0):
    if name == "ridge":
        return Ridge(alpha=1.0), "cpu"
    if name == "rf":
        return RandomForestRegressor(n_estimators=120, min_samples_leaf=2,
                                     n_jobs=-1, random_state=seed), "cpu"
    if name == "hgb":
        return HistGradientBoostingRegressor(max_iter=400, max_depth=6,
                                             learning_rate=0.08,
                                             l2_regularization=1.0,
                                             random_state=seed), "cpu"
    if name == "xgb":
        if not HAS_XGB:
            raise RuntimeError("xgboost unavailable; use hgb")
        return XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.08,
                            subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                            n_jobs=-1, tree_method="hist", random_state=seed), "cpu"
    if name == "mlp_gpu":
        return TorchMLP(seed=seed), "cuda-if-available"
    raise ValueError(f"unknown model {name}")


def fit_predict(X_tr: pd.DataFrame, y_tr: np.ndarray, X_te: pd.DataFrame,
                name: str, seed: int = 0,
                sample_weight: np.ndarray | None = None) -> FitResult:
    """Fit on log1p(y) and return predictions in log space (V1 convention).

    ``sample_weight`` is used by EXP-03's target-domain augmentation. It is
    supported by ridge/rf/hgb/xgb; the torch MLP ignores it (documented).
    """
    est, device = build_estimator(name, seed)
    y_log = np.log1p(np.asarray(y_tr, dtype=float))
    if name == "mlp_gpu":
        Xtr = X_tr.to_numpy(dtype=np.float32)
        Xte = X_te.to_numpy(dtype=np.float32)
        t0 = time.perf_counter()
        est.fit(Xtr, y_log)
        t1 = time.perf_counter()
        pred = est.predict(Xte)
        t2 = time.perf_counter()
        device = est.device
    else:
        pre = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                              ("sc", StandardScaler())]), list(X_tr.columns)),
        ], remainder="drop")
        pipe = Pipeline([("pre", pre), ("est", est)])
        t0 = time.perf_counter()
        if sample_weight is not None:
            pipe.fit(X_tr, y_log, est__sample_weight=np.asarray(sample_weight, dtype=float))
        else:
            pipe.fit(X_tr, y_log)
        t1 = time.perf_counter()
        pred = pipe.predict(X_te)
        t2 = time.perf_counter()
    # V1 clips log predictions to [-50, 20] before expm1 to avoid overflow.
    pred = np.clip(np.asarray(pred, dtype=float), -50.0, 20.0)
    return FitResult(pred, t1 - t0, t2 - t1, device)


def to_resource_space(y_pred_log: np.ndarray, y_true: np.ndarray | None = None) -> np.ndarray:
    y = np.expm1(np.clip(y_pred_log, -50.0, 20.0))
    y = np.clip(y, 0.0, None)
    if not np.all(np.isfinite(y)):
        cap = float(np.max(y_true) * 10.0) if y_true is not None and len(y_true) else 1.0
        y = np.where(np.isfinite(y), y, max(cap, 1.0))
    return y
