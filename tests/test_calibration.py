"""Synthetic calibration, ablation and out-of-time checks."""

from datetime import UTC, datetime, timedelta, timezone

import numpy as np
import pytest

from followscore.model import LogisticModel, chronological_folds, cross_validate


def test_prevalence_baseline_corrects_class_balanced_intercept():
    x = np.zeros((100, 1))
    y = np.array([1] * 10 + [0] * 90)
    cv = cross_validate(x, y, ["noise"])
    assert cv["oof"] == pytest.approx([0.1] * 100)
    assert cv["oof_brier"] == pytest.approx(0.09)
    assert cv["baseline_brier"] == pytest.approx(0.09)
    assert cv["raw_brier"] == pytest.approx(0.25)
    assert cv["tested"] == 100


def test_sigmoid_round_trip_and_skewed_data(tmp_path):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(500, 2))
    y = (rng.random(500) < 1 / (1 + np.exp(2.8 - 1.6 * x[:, 0]))).astype(int)
    names = ["signal", "noise"]
    m = LogisticModel(names).fit_calibrated(x, y)
    assert m.calibration["method"] == "sigmoid"
    p = m.predict_proba(x)
    assert np.mean(p) == pytest.approx(np.mean(y), abs=0.02)
    assert np.all(np.diff(p[np.argsort(m.logits(x))]) >= 0)
    m.save(tmp_path / "m.json")
    assert LogisticModel.load(tmp_path / "m.json").predict_proba(x) == pytest.approx(p)
    cv = cross_validate(x, y, names)
    assert cv["oof_brier"] < cv["baseline_brier"] < cv["raw_brier"]
    assert cv["oof_auc"] > 0.72
    m.fit(x, y)
    assert m.calibration is None


@pytest.mark.parametrize(
    "field,bad",
    [
        ("method", "other"),
        ("slope", -1),
        ("slope", True),
        ("offset", float("inf")),
        ("offset", None),
    ],
)
def test_bad_calibration_cannot_load(field, bad):
    obj = LogisticModel(["x"]).fit_calibrated([[0], [1]], [0, 1]).to_dict()
    obj["calibration"][field] = bad
    with pytest.raises(ValueError, match="calibration"):
        LogisticModel.from_dict(obj)


def test_tiny_and_impossible_folds_are_explained():
    x = np.arange(4)[:, None]
    y = np.array([1, 0, 1, 0])
    cv = cross_validate(x, y, ["x"])
    assert cv["folds"] == 2 and all(r["calibration"] == "prevalence" for r in cv["windows"])
    assert cv["oof"] == [0.5] * 4
    with pytest.raises(ValueError, match="two"):
        cross_validate(x, y, ["x"], folds=1)
    with pytest.raises(ValueError, match="both"):
        LogisticModel(["x"]).fit_calibrated(x, [1] * 4)
    cv = cross_validate(x, [1] * 4, ["x"])
    assert cv["folds"] == cv["tested"] == 0 and cv["oof_auc"] is None
    assert cv["oof_brier"] is cv["baseline_brier"] is None


def test_utc_days_stay_together_with_strictly_earlier_training():
    dt = datetime(2024, 1, 1, 23, tzinfo=UTC)
    dates = [dt + timedelta(days=i) for i in [3, 0, 1, 2, 1, 0, 2, 3]]
    dates[1] = dt.astimezone(timezone(timedelta(hours=3)))
    seen = []
    for train, test in chronological_folds(dates, 3):
        assert len(test) == 2
        assert max(dates[i] for i in train) < min(dates[i] for i in test)
        seen.extend(test)
    assert sorted(seen) == [0, 2, 3, 4, 6, 7]


def test_no_future_labels_or_features_reach_calibration_or_baseline():
    dates = [datetime(2025, 1, 1, tzinfo=UTC) + timedelta(days=i // 10) for i in range(40)]
    x = np.arange(40, dtype=float)[:, None]
    y = np.tile([0, 0, 0, 0, 1], 8)

    def validate():
        return cross_validate(x, y, ["x"], folds=3, dates=dates, half_life_days=365)

    first = validate()
    assert first["tested"] == 30 and first["oof"][:10] == [None] * 10
    assert first["baseline_brier"] == pytest.approx(0.16)
    assert all(w["last_train"] < w["first_test"] for w in first["windows"])
    y[30:] = 1
    x[30:] = 1e4
    last = validate()
    assert last["oof"][:30] == first["oof"][:30]
    assert last["windows"] == first["windows"]
    assert last["baseline_brier"] == pytest.approx((0.16 * 2 + 0.64) / 3)
    y[:30] = 0
    assert validate()["tested"] == 0
    with pytest.raises(ValueError, match="dated"):
        cross_validate(x, y, ["x"], dates=dates[1:])


def test_same_day_is_not_a_chronological_holdout():
    day = datetime(2025, 1, 1, tzinfo=UTC)
    cv = cross_validate([[1], [0], [1], [0]], [1, 0, 1, 0], ["x"], dates=[day] * 4)
    assert cv["tested"] == 0 and cv["oof"] == [None] * 4
    assert not cv["windows"]


def test_ablations_and_constrained_refit():
    rng = np.random.default_rng(34)
    x = rng.normal(size=(300, 4))
    y = (x[:, 1] - 2 * x[:, 0] + x[:, 2] + x[:, 3] > 0).astype(int)
    names = ["pillar:inverted", "pillar:positive", "strong_engagement", "log_followers"]

    def fit(variant):
        return LogisticModel(names, variant=variant).fit(x, y)

    full = fit("full")
    assert full.coef_[0] < 0
    constrained = fit("nonnegative")
    assert constrained.coef_[0] == 0 and constrained.coef_[1] > 0
    assert constrained.coef_[3] != pytest.approx(full.coef_[3])
    bad = constrained.to_dict()
    bad["coef"][0] = -0.5
    with pytest.raises(ValueError, match="constrained"):
        LogisticModel.from_dict(bad)
    assert fit("no_topics").coef_[:2].tolist() == [0, 0]
    content = fit("content")
    changed = x.copy()
    changed[:, 2] = 100
    assert content.predict_proba(x) == pytest.approx(content.predict_proba(changed))
    with pytest.raises(ValueError, match="variant"):
        fit("unknown")
