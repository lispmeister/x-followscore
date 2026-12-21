"""Recency-weighted, L2-regularized logistic regression with standardized features.

The previous generation fitted unstandardized features under heavy L2, which
collapsed predicted keep probabilities into a narrow band. Here every feature is
z-scored with statistics fitted on the training fold only, class weights balance
the keep minority, and evaluation uses stratified k-fold cross-validation with
AUC and Brier score. Implemented with numpy only.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np


class StandardScaler:
    """Z-score standardization; constant columns are left unscaled (std = 1)."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, x: np.ndarray, weights: np.ndarray | None = None) -> StandardScaler:
        x = np.asarray(x, dtype=float)
        if weights is None:
            self.mean_ = x.mean(axis=0)
            var = x.var(axis=0)
        else:
            w = np.asarray(weights, dtype=float)
            w = w / w.sum()
            self.mean_ = (w[:, None] * x).sum(axis=0)
            var = (w[:, None] * (x - self.mean_) ** 2).sum(axis=0)
        std = np.sqrt(var)
        self.scale_ = np.where(std < 1e-12, 1.0, std)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("scaler is not fitted")
        return (np.asarray(x, dtype=float) - self.mean_) / self.scale_

    def fit_transform(self, x: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
        return self.fit(x, weights).transform(x)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def class_weights(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    n = len(y)
    out = np.ones(n)
    for cls in (0, 1):
        k = int((y == cls).sum())
        if k:
            out[y == cls] = n / (2.0 * k)
    return out


@dataclass
class LogisticModel:
    feature_names: list[str]
    l2: float = 1.0
    scaler: StandardScaler = field(default_factory=StandardScaler)
    coef_: np.ndarray | None = None
    intercept_: float = 0.0
    training_counts: tuple[int, int] | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    feature_signature: str | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.l2) or self.l2 < 0:
            raise ValueError("L2 regularization must be finite and nonnegative")

    def validate(self) -> None:
        for name, vector in (
            ("coef", self.coef_),
            ("mean", self.scaler.mean_),
            ("scale", self.scaler.scale_),
        ):
            if (
                vector is None
                or vector.shape != (len(self.feature_names),)
                or not np.isfinite(vector).all()
            ):
                raise ValueError(f"Invalid model {name}")
        if not math.isfinite(self.intercept_) or np.any(self.scaler.scale_ <= 0):
            raise ValueError("Invalid model intercept or scale")

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        *,
        balance_classes: bool = True,
        max_iter: int = 100,
        tol: float = 1e-9,
    ) -> LogisticModel:
        """Fit by Newton-Raphson (IRLS) on standardized features."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float).copy()
        if (
            x.shape != (len(y), len(self.feature_names))
            or y.ndim != 1
            or w.shape != y.shape
            or not np.isfinite(x).all()
            or not np.isin(y, [0, 1]).all()
            or not np.isfinite(w).all()
            or (w < 0).any()
            or not w.sum() > 0
        ):
            raise ValueError("Invalid training data or weights")
        if balance_classes:
            w = w * class_weights(y)
        w = w / w.mean()
        xs = self.scaler.fit_transform(x, w)
        xd = np.hstack([np.ones((len(xs), 1)), xs])
        theta = np.zeros(xd.shape[1])
        reg = np.full(xd.shape[1], float(self.l2))
        reg[0] = 0.0  # do not penalize the intercept
        for _ in range(max_iter):
            p = _sigmoid(xd @ theta)
            grad = xd.T @ (w * (p - y)) + reg * theta
            s = w * p * (1 - p)
            hess = (xd.T * s) @ xd + np.diag(reg) + 1e-9 * np.eye(xd.shape[1])
            step = np.linalg.solve(hess, grad)
            theta = theta - step
            if np.max(np.abs(step)) < tol:
                break
        self.intercept_ = float(theta[0])
        self.coef_ = theta[1:]
        self.training_counts = (int((y == 1).sum()), int((y == 0).sum()))
        self.validate()
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("model is not fitted")
        xs = self.scaler.transform(np.atleast_2d(np.asarray(x, dtype=float)))
        return _sigmoid(xs @ self.coef_ + self.intercept_)

    def weights(self) -> list[tuple[str, float]]:
        if self.coef_ is None:
            return []
        pairs = list(zip(self.feature_names, (float(c) for c in self.coef_), strict=True))
        return sorted(pairs, key=lambda kv: -abs(kv[1]))

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": self.feature_names,
            "feature_signature": self.feature_signature,
            "training_counts": self.training_counts,
            "metrics": self.metrics,
            "l2": self.l2,
            "coef": None if self.coef_ is None else [float(c) for c in self.coef_],
            "intercept": self.intercept_,
            "mean": None if self.scaler.mean_ is None else self.scaler.mean_.tolist(),
            "scale": None if self.scaler.scale_ is None else self.scaler.scale_.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LogisticModel:
        if not isinstance(d, dict) or not isinstance(d.get("feature_names"), list):
            raise ValueError("Invalid model schema")
        m = cls(feature_names=list(d["feature_names"]), l2=float(d.get("l2", 1.0)))
        m.feature_signature = d.get("feature_signature")
        counts = d.get("training_counts")
        if isinstance(counts, (list, tuple)) and len(counts) == 2:
            m.training_counts = (int(counts[0]), int(counts[1]))
        m.metrics = d.get("metrics") or {}
        if d.get("coef") is not None:
            m.coef_ = np.asarray(d["coef"], dtype=float)
        m.intercept_ = float(d.get("intercept", 0.0))
        if d.get("mean") is not None:
            m.scaler.mean_ = np.asarray(d["mean"], dtype=float)
            m.scaler.scale_ = np.asarray(d["scale"], dtype=float)
        m.validate()
        return m

    def save(self, path: str | Path) -> None:
        self.validate()
        data = json.dumps(self.to_dict(), indent=2, allow_nan=False)
        target = Path(path)
        fh = NamedTemporaryFile(mode="w", dir=target.parent, encoding="utf-8", delete=False)
        tmp = Path(fh.name)
        try:
            with fh:
                fh.write(data)
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path) -> LogisticModel:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def roc_auc(y: np.ndarray, p: np.ndarray) -> float | None:
    """Rank-based ROC AUC with tie handling; None if only one class present."""
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=float)
    sorted_p = p[order]
    i = 0
    while i < len(p):
        j = i
        while j + 1 < len(p) and sorted_p[j + 1] == sorted_p[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    r_pos = ranks[y == 1].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 5) -> list[dict[str, float]]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    table = []
    for b in range(bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (p >= lo) & (p < hi if b < bins - 1 else p <= hi)
        if mask.any():
            table.append(
                {
                    "bin_low": float(lo),
                    "bin_high": float(hi),
                    "n": int(mask.sum()),
                    "mean_pred": float(p[mask].mean()),
                    "observed": float(y[mask].mean()),
                }
            )
    return table


def stratified_folds(y: np.ndarray, k: int, seed: int = 7) -> list[np.ndarray]:
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    folds: list[list[int]] = [[] for _ in range(k)]
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        for i, ix in enumerate(idx):
            folds[i % k].append(int(ix))
    return [np.asarray(sorted(f), dtype=int) for f in folds]


def cross_validate(
    x: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    sample_weight: np.ndarray | None = None,
    l2: float = 1.0,
    folds: int = 5,
    seed: int = 7,
) -> dict[str, Any]:
    """Out-of-fold predictions from stratified k-fold CV, with AUC and Brier."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=int)
    w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    min_class = int(min((y == 0).sum(), (y == 1).sum()))
    k = max(2, min(folds, min_class)) if min_class >= 2 else 0
    oof = np.full(len(y), np.nan)
    fold_aucs: list[float] = []
    if k:
        for test_idx in stratified_folds(y, k, seed):
            train_mask = np.ones(len(y), dtype=bool)
            train_mask[test_idx] = False
            if len(np.unique(y[train_mask])) < 2:
                continue
            m = LogisticModel(feature_names, l2=l2).fit(x[train_mask], y[train_mask], w[train_mask])
            oof[test_idx] = m.predict_proba(x[test_idx])
            a = roc_auc(y[test_idx], oof[test_idx])
            if a is not None:
                fold_aucs.append(a)
    valid = ~np.isnan(oof)
    result: dict[str, Any] = {
        "n": int(len(y)),
        "positives": int((y == 1).sum()),
        "negatives": int((y == 0).sum()),
        "folds": k,
        "oof_auc": roc_auc(y[valid], oof[valid]) if valid.any() else None,
        "oof_brier": brier_score(y[valid], oof[valid]) if valid.any() else None,
        "fold_auc_mean": float(np.mean(fold_aucs)) if fold_aucs else None,
        "fold_auc_std": float(np.std(fold_aucs)) if fold_aucs else None,
        "calibration": calibration_table(y[valid], oof[valid]) if valid.any() else [],
        "oof": [None if np.isnan(v) else float(v) for v in oof],
    }
    if valid.any():
        result["oof_prob_min"] = float(np.min(oof[valid]))
        result["oof_prob_max"] = float(np.max(oof[valid]))
        result["oof_prob_std"] = float(np.std(oof[valid]))
    return result
