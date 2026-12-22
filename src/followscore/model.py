"""Recency-weighted, L2-regularized logistic regression with standardized features.

Each fold fits its own scaler, balanced regression and held-out sigmoid.
Stratified and rolling-origin evaluation compare the calibrated predictor
to the uncalibrated model and the training fold's keep rate.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np

VARIANTS = ("full", "content", "nonnegative", "no_topics")
PERSONAL = {
    "affinity_a1",
    "affinity_a2",
    "known_identity",
    "log_readwise_saves",
    "engagement_recency",
    "save_recency",
    "strong_engagement",
    "weak_engagement",
}


def _constrained_fit(x, y, w, reg, bounded):
    """Projected accelerated gradient with a global logistic Hessian bound."""
    lipschitz = np.linalg.eigvalsh((x.T * w) @ x)[-1] / 4 + reg.max()
    theta = np.zeros(x.shape[1])
    z = theta.copy()
    for i in range(1, 1001):
        grad = x.T @ (w * (_sigmoid(x @ z) - y)) + reg * z
        nxt = z - grad / lipschitz
        nxt[bounded] = np.maximum(0, nxt[bounded])
        if np.max(np.abs(nxt - theta)) < 1e-9:
            return nxt
        z = nxt + (i - 1) / (i + 2) * (nxt - theta)
        theta = nxt
    return theta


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
    variant: str = "full"
    observed_only: bool = False
    calibration: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.l2) or self.l2 < 0:
            raise ValueError("L2 regularization must be finite and nonnegative")
        if self.variant not in VARIANTS or type(self.observed_only) is not bool:
            raise ValueError("Invalid training variant or evidence selection")

    def validate(self) -> None:
        self.__post_init__()
        if not isinstance(self.metrics, dict):
            raise ValueError("Invalid training metrics")
        if self.calibration is not None:
            c = self.calibration
            if (
                not isinstance(c, dict)
                or c.get("method") not in {"sigmoid", "prevalence"}
                or any(
                    type(c.get(k)) not in (int, float) or not math.isfinite(c[k])
                    for k in ("slope", "offset")
                )
                or c["slope"] < 0
            ):
                raise ValueError("Invalid probability calibration")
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
        if self.variant == "nonnegative" and any(
            name.startswith("pillar:") and weight < 0 for name, weight in self.weights()
        ):
            raise ValueError("Negative coefficient on constrained pillar")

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
        self.calibration = None
        if self.variant in {"content", "no_topics"}:
            # Keep the exported column layout stable. Excluded columns are
            # constant zero at fit time, hence their coefficients are zero.
            x = x.copy()
            excluded = [
                i
                for i, name in enumerate(self.feature_names)
                if (
                    name in PERSONAL
                    if self.variant == "content"
                    else name.startswith(("pillar:", "off_topic:"))
                    or name in {"post_topic_rate", "bio_topic_hits"}
                )
            ]
            x[:, excluded] = 0.0
        if balance_classes:
            w = w * class_weights(y)
        w = w / w.mean()
        xs = self.scaler.fit_transform(x, w)
        xd = np.hstack([np.ones((len(xs), 1)), xs])
        theta = np.zeros(xd.shape[1])
        reg = np.full(xd.shape[1], float(self.l2))
        reg[0] = 0.0  # do not penalize the intercept
        if self.variant == "nonnegative":
            bounded = [
                i + 1 for i, name in enumerate(self.feature_names) if name.startswith("pillar:")
            ]
            theta = _constrained_fit(xd, y, w, reg, bounded)
            max_iter = 0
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

    def logits(self, x: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("model is not fitted")
        xs = self.scaler.transform(np.atleast_2d(np.asarray(x, dtype=float)))
        return xs @ self.coef_ + self.intercept_

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        z = self.logits(x)
        if self.calibration is not None:
            z = self.calibration["slope"] * z + self.calibration["offset"]
        return _sigmoid(z)

    def fit_calibrated(
        self,
        x: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        *,
        folds: int = 5,
        seed: int = 7,
    ) -> LogisticModel:
        """Fit a monotone sigmoid to held-out logits at natural class prevalence."""
        y = np.asarray(y, dtype=float)
        x = np.asarray(x, dtype=float)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        if folds < 2:
            raise ValueError("Expected at least two calibration folds")
        if len(np.unique(y)) != 2:
            raise ValueError("Calibration requires both keep and cut labels")
        self.fit(x, y, w)
        count = int(min(y.sum(), len(y) - y.sum()))
        k = min(folds, count)
        # A tiny or uninformative sample supports only a constant prediction.
        prior = float(y.mean())
        self.calibration = {
            "method": "prevalence",
            "slope": 0.0,
            "offset": math.log(prior / (1 - prior)),
        }
        if k >= 2 and np.any(np.abs(self.coef_) > 1e-10):
            scores = np.empty(len(y))
            for test in stratified_folds(y, k, seed):
                train = np.ones(len(y), bool)
                train[test] = False
                inner = LogisticModel(self.feature_names, l2=self.l2, variant=self.variant)
                inner.fit(x[train], y[train], w[train])
                scores[test] = inner.logits(x[test])
            if scores.std() > 1e-10:
                # Do not class-balance the calibration fit. Convert back from
                # standardized logit units before serializing the transform.
                cal = LogisticModel(["logit"]).fit(scores[:, None], y, balance_classes=False)
                slope = float(cal.coef_[0] / cal.scaler.scale_[0])
                if slope > 0:
                    self.calibration = {
                        "method": "sigmoid",
                        "slope": slope,
                        "offset": float(cal.intercept_ - slope * cal.scaler.mean_[0]),
                    }
        self.validate()
        return self

    def weights(self) -> list[tuple[str, float]]:
        if self.coef_ is None:
            return []
        pairs = list(zip(self.feature_names, (float(c) for c in self.coef_), strict=True))
        return sorted(pairs, key=lambda kv: -abs(kv[1]))

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": self.feature_names,
            "feature_signature": self.feature_signature,
            "variant": self.variant,
            "observed_only": self.observed_only,
            "calibration": self.calibration,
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
        m = cls(
            feature_names=list(d["feature_names"]),
            l2=float(d.get("l2", 1.0)),
            variant=d.get("variant", "full"),
            observed_only=d.get("observed_only", False),
            calibration=d.get("calibration"),
        )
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


def chronological_folds(dates: list[datetime], k: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding training windows with whole UTC days held out together."""
    days = np.array([dt.astimezone(UTC).date().toordinal() for dt in dates])
    unique = np.unique(days)
    if len(unique) < 2:
        return []
    parts = np.array_split(unique, min(k + 1, len(unique)))
    return [
        (np.flatnonzero(days < test[0]), np.flatnonzero((days >= test[0]) & (days <= test[-1])))
        for test in parts[1:]
    ]


def cross_validate(
    x: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    sample_weight: np.ndarray | None = None,
    l2: float = 1.0,
    folds: int = 5,
    seed: int = 7,
    variant: str = "full",
    dates: list[datetime] | None = None,
    half_life_days: float | None = None,
) -> dict[str, Any]:
    """Outer test labels never enter the scaler, calibration or baseline fit."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=int)
    w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    if folds < 2:
        raise ValueError("Expected at least two validation folds")
    if dates is None:
        k = min(folds, int((y == 0).sum()), int((y == 1).sum()))
        splits = (
            [(np.setdiff1d(np.arange(len(y)), test), test) for test in stratified_folds(y, k, seed)]
            if k >= 2
            else []
        )
    else:
        if len(dates) != len(y) or any(t.tzinfo is None for t in dates):
            raise ValueError("Chronological validation requires one dated decision per row")
        splits = chronological_folds(dates, folds)
    oof = np.full(len(y), np.nan)
    raw = oof.copy()
    baseline = oof.copy()
    fold_aucs = []
    windows = []
    for train, test in splits:
        if len(np.unique(y[train])) < 2:
            continue
        train_weights = w[train]
        if dates is not None and half_life_days is not None:
            cutoff = min(dates[i] for i in test)
            days = np.array([(cutoff - dates[i]).total_seconds() / 86400 for i in train])
            train_weights = np.maximum(0.05, 0.5 ** (days / max(half_life_days, 1e-6)))
        model = LogisticModel(feature_names, l2=l2, variant=variant)
        model.fit_calibrated(x[train], y[train], train_weights, folds=folds, seed=seed)
        oof[test] = model.predict_proba(x[test])
        raw[test] = _sigmoid(model.logits(x[test]))
        baseline[test] = y[train].mean()
        auc = roc_auc(y[test], oof[test])
        if auc is not None:
            fold_aucs.append(auc)
        window = {
            "train": len(train),
            "test": len(test),
            "keep_rate": float(y[train].mean()),
            "calibration": model.calibration["method"],
        }
        if dates is not None:
            window.update(
                {
                    "last_train": max(dates[i] for i in train).isoformat(),
                    "first_test": min(dates[i] for i in test).isoformat(),
                }
            )
        windows.append(window)
    valid = ~np.isnan(oof)

    def brier(p):
        return brier_score(y[valid], p[valid]) if valid.any() else None

    result: dict[str, Any] = {
        "n": int(len(y)),
        "tested": int(valid.sum()),
        "positives": int((y == 1).sum()),
        "negatives": int((y == 0).sum()),
        "folds": len(windows),
        "windows": windows,
        "oof_auc": roc_auc(y[valid], oof[valid]) if valid.any() else None,
        "raw_auc": roc_auc(y[valid], raw[valid]) if valid.any() else None,
        "oof_brier": brier(oof),
        "raw_brier": brier(raw),
        "baseline_brier": brier(baseline),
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
