import json

import numpy as np

from followscore.config import load_config
from followscore.features import AccountFeatures
from followscore.judge import (
    MockJudge,
    build_rubric_prompt,
    parse_judge_response,
    run_judge,
    select_few_shots,
)
from followscore.model import (
    LogisticModel,
    StandardScaler,
    brier_score,
    cross_validate,
    roc_auc,
    stratified_folds,
)


def _data(n: int = 400, seed: int = 0):
    rng = np.random.default_rng(seed)
    # features on wildly different scales, as in real data (counts vs 0/1 flags)
    x = np.column_stack(
        [
            rng.normal(0, 1, n) * 1000,
            rng.integers(0, 2, n),
            rng.normal(5, 2, n),
            np.ones(n),
        ]
    )
    logits = 1.5 * (x[:, 0] / 1000) + 2.0 * x[:, 1] - 0.5 * (x[:, 2] - 5) / 2
    y = (rng.random(n) < 1 / (1 + np.exp(-logits))).astype(int)
    return x, y


def test_scaler_standardizes_and_handles_constant_columns() -> None:
    x, _ = _data()
    z = StandardScaler().fit_transform(x)
    assert np.allclose(z[:, :3].mean(axis=0), 0, atol=1e-9)
    assert np.allclose(z[:, :3].std(axis=0), 1, atol=1e-9)
    assert np.all(z[:, 3] == 0)


def test_standardized_model_separates_and_spreads_probabilities() -> None:
    x, y = _data()
    m = LogisticModel(["big", "flag", "mid", "const"], l2=1.0).fit(x, y)
    p = m.predict_proba(x)
    assert roc_auc(y, p) > 0.8
    # v8 regression: unstandardized fits collapsed probabilities into a narrow band
    assert p.max() - p.min() > 0.6
    weights = dict(m.weights())
    assert weights["big"] > 0 and weights["flag"] > 0


def test_cross_validation_metrics() -> None:
    x, y = _data()
    cv = cross_validate(x, y, ["big", "flag", "mid", "const"], folds=5)
    assert cv["folds"] == 5
    assert cv["oof_auc"] > 0.8
    assert 0 < cv["oof_brier"] < 0.25
    assert cv["calibration"]
    assert all(v is not None for v in cv["oof"])


def test_stratified_folds_keep_classes() -> None:
    _, y = _data(100)
    folds = stratified_folds(y, 5)
    assert sum(len(f) for f in folds) == 100
    assert len(set(np.concatenate(folds))) == 100
    for f in folds:
        assert set(y[f]) == {0, 1}


def test_auc_ties_and_single_class() -> None:
    assert roc_auc(np.array([0, 1]), np.array([0.5, 0.5])) == 0.5
    assert roc_auc(np.array([1, 1]), np.array([0.1, 0.9])) is None
    assert brier_score(np.array([1, 0]), np.array([1.0, 0.0])) == 0.0


def test_model_roundtrip(tmp_path) -> None:
    x, y = _data(100)
    m = LogisticModel(["a", "b", "c", "d"]).fit(x, y)
    m.save(tmp_path / "m.json")
    m2 = LogisticModel.load(tmp_path / "m.json")
    assert m2.training_counts == m.training_counts
    assert LogisticModel.from_dict(m.to_dict()).training_counts == m.training_counts
    assert np.allclose(m.predict_proba(x), m2.predict_proba(x))


def _acct(uid: str, handle: str, decision: str | None = None) -> AccountFeatures:
    return AccountFeatures(
        user_id=uid,
        username=handle,
        name=handle,
        description="bio",
        followers=10,
        decision=decision,
    )


def test_judge_prompt_and_parsing() -> None:
    cfg = load_config()
    feats = {
        "1": _acct("1", "alice_systems", "keep"),
        "2": _acct("2", "carol_promo", "cut"),
        "3": _acct("3", "bob_physics"),
    }
    shots = select_few_shots(feats)
    assert {s["user_decision"] for s in shots} == {"keep", "cut"}
    prompt = build_rubric_prompt([feats["3"]], [g.name for g in cfg.pillars], shots)
    assert "four axes" in prompt and "bob_physics" in prompt and "suggested_bucket" in prompt
    answer = (
        "```json\n"
        + json.dumps(
            {
                "results": [
                    {
                        "handle": "@bob_physics",
                        "suggested_bucket": "Likely keep",
                        "archetype": "builder_researcher",
                        "affinity": "A0",
                        "topic_pillars": ["science_scifi"],
                        "feed_cost": "low",
                    }
                ]
            }
        )
        + "\n```"
    )
    parsed = parse_judge_response(answer)
    assert parsed["bob_physics"]["suggested_bucket"] == "Likely keep"
    bad = parse_judge_response(json.dumps([{"handle": "x_y", "suggested_bucket": "Nuke"}]))
    assert bad["x_y"]["suggested_bucket"] == "Ask"


def test_mock_judge_offline() -> None:
    feats = [_acct("3", "bob_physics")]
    out = run_judge(MockJudge(), feats, "prompt")
    assert out["3"]["reason"] == "mock judge"
