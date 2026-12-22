"""Regressions for post-cache bias, judge verdicts and locked/private accounts.

Synthetic fixtures only. Every handle and id here is invented.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from followscore.config import PACKAGED_CONFIG_DIR, load_config
from followscore.features import (
    build_features,
    model_feature_names,
    model_vector,
    training_rows,
)
from followscore.ingest import ingest_account_posts, ingest_following
from followscore.model import LogisticModel
from followscore.policy import ASK, LIKELY_CUT, LIKELY_KEEP, PROTECT, classify
from followscore.store import Store

CFG = load_config(PACKAGED_CONFIG_DIR)

NOISE = [
    "Dinner was great, thanks everyone!",
    "gm friends, happy friday",
    "lol this is hilarious",
    "RT @someone_else: weekend plans?",
    "@someone_else same here",
    "Movie night tonight",
]
TOPIC = [
    "New open source compiler release for linux",
    "Notes on distributed systems and databases",
    "Rust programming languages meetup",
]


def _user(uid: str, handle: str, bio: str = "hello", protected: bool = False) -> dict:
    return {
        "id": uid,
        "username": handle,
        "name": handle,
        "description": bio,
        "protected": protected,
        "created_at": "2018-01-01T00:00:00.000Z",
        "most_recent_post": {"id": f"9{uid}", "created_at": "2026-12-10T00:00:00.000Z"},
        "public_metrics": {"followers_count": 800, "following_count": 10, "post_count": 900},
    }


def _snapshot(tmp_path: Path, name: str, users: list[dict]) -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(users), encoding="utf-8")
    return p


def _add_posts(store: Store, uid: str, texts: list[str], prefix: str, source: str) -> None:
    for i, t in enumerate(texts):
        store.upsert_account_post(
            f"{prefix}{uid}_{i}",
            uid,
            created_at=f"2026-12-{10 - (i % 9):02d}T00:00:00Z",
            text=t,
            is_repost=t.startswith("RT @"),
            is_reply=t.startswith("@"),
            source=source,
        )


def _fit(store: Store) -> LogisticModel:
    rows, labels, weights, _ = training_rows(store, CFG)
    x = np.array([model_vector(f, CFG) for f in rows])
    return LogisticModel(feature_names=model_feature_names(CFG)).fit(
        x, np.array(labels, float), np.array(weights)
    )


def _prob(model: LogisticModel, store: Store, uid: str) -> float:
    f = build_features(store, CFG)[uid]
    return float(model.predict_proba(np.array([model_vector(f, CFG)]))[0])


def test_model_inputs_ignore_cached_post_count_and_feed_cost() -> None:
    names = model_feature_names(CFG)
    for biased in ("has_posts", "log_cached_posts", "post_topic_hits", "feed_cost"):
        assert biased not in names
    assert "post_topic_rate" in names


def test_fetching_noise_posts_does_not_inflate_low_scoring_account(
    store: Store, tmp_path: Path
) -> None:
    """Selection bias: kept training rows carry extra cached posts (likes, earlier
    fetches) while cut rows carry few. Fetching posts for a cut candidate must not
    make the model treat it like a kept account."""
    kept = [
        _user(str(1000 + i), f"kept_user_{i}", "Open source compiler hacker") for i in range(12)
    ]
    cut = [_user(str(2000 + i), f"cut_user_{i}", "just posting") for i in range(24)]
    target = _user("3000", "candidate_noise", "just posting")
    ingest_following(
        store,
        _snapshot(tmp_path, "following_2026-12-01.json", kept + cut + [target]),
        taken_at="2026-12-01T00:00:00Z",
    )
    for i, u in enumerate(kept):
        # kept accounts: topic posts plus extra posts captured from likes
        _add_posts(store, u["id"], TOPIC + NOISE[:3] + NOISE[: 2 + i % 3], "k", "like")
        store.add_decision("keep", user_id=u["id"], decided_at="2026-12-12T00:00:00Z")
    for i, u in enumerate(cut):
        _add_posts(store, u["id"], NOISE[: 3 + i % 2], "c", "following")
        store.add_decision("cut", user_id=u["id"], decided_at="2026-12-12T00:00:00Z")
    _add_posts(store, target["id"], NOISE[:3], "t", "following")
    store.commit()

    model = _fit(store)
    before_f = build_features(store, CFG)[target["id"]]
    before_p = _prob(model, store, target["id"])
    before_bucket = classify(before_f, CFG, before_p).bucket
    assert before_bucket != LIKELY_KEEP

    fetched = tmp_path / "account_posts.json"
    fetched.write_text(
        json.dumps(
            {
                "@candidate_noise": [
                    {
                        "id": f"f{i}",
                        "created_at": f"2026-12-{1 + i:02d}T00:00:00Z",
                        "text": t,
                    }
                    for i, t in enumerate(NOISE * 2)
                ]
            }
        ),
        encoding="utf-8",
    )
    assert ingest_account_posts(store, fetched)["stored"] == 12

    after_f = build_features(store, CFG)[target["id"]]
    after_p = _prob(model, store, target["id"])
    assert after_f.cached_post_count > before_f.cached_post_count + 8
    assert after_p <= before_p + 0.02, (before_p, after_p)
    assert classify(after_f, CFG, after_p).bucket != LIKELY_KEEP


def test_topic_signal_is_share_of_posts_not_post_volume(store: Store, tmp_path: Path) -> None:
    a = _user("4001", "few_posts")
    b = _user("4002", "many_posts")
    ingest_following(
        store, _snapshot(tmp_path, "following_2026-12-01.json", [a, b]), "2026-12-01T00:00:00Z"
    )
    _add_posts(store, "4001", TOPIC[:1] + NOISE[:1], "a", "following")
    _add_posts(store, "4002", (TOPIC[:1] + NOISE[:1]) * 6, "b", "following")
    store.commit()
    feats = build_features(store, CFG)
    fa, fb = feats["4001"], feats["4002"]
    assert fa.cached_post_count != fb.cached_post_count
    assert fa.post_topic_rate == fb.post_topic_rate == 0.5
    assert fa.pillars == fb.pillars
    assert model_vector(fa, CFG) == model_vector(fb, CFG)


def _feat(**kw):
    from followscore.features import AccountFeatures

    base = dict(user_id="1", username="someone", name="Someone", description="hi", followers=100)
    base.update(kw)
    return AccountFeatures(**base)


def test_confident_judge_cut_is_not_overridden_into_likely_keep() -> None:
    f = _feat(archetype="builder_researcher", pillars={"space": 0.6}, post_topic_hits=1)
    assert classify(f, CFG, keep_prob=0.95).bucket == LIKELY_KEEP
    cut = {"suggested_bucket": LIKELY_CUT, "confidence": 0.85, "reason": "off-topic posts"}
    v = classify(f, CFG, keep_prob=0.95, judge=cut)
    assert v.bucket == LIKELY_CUT and v.reason.startswith("judge:")
    # dormant accounts judged cut likewise
    d = _feat(dormant=True, archetype="dormant")
    assert classify(d, CFG, keep_prob=0.9, judge=cut).bucket == LIKELY_CUT
    # low-confidence judge cut: never Likely keep, surfaced as Ask
    low = {"suggested_bucket": LIKELY_CUT, "confidence": 0.4, "reason": "maybe"}
    assert classify(f, CFG, keep_prob=0.95, judge=low).bucket == ASK


def test_judge_keep_and_protect_are_symmetric() -> None:
    off = _feat(archetype="unknown")
    assert classify(off, CFG, keep_prob=0.1).bucket == LIKELY_CUT
    keep = {"suggested_bucket": LIKELY_KEEP, "confidence": 0.8, "reason": "great posts"}
    assert classify(off, CFG, keep_prob=0.1, judge=keep).bucket == LIKELY_KEEP
    low_keep = {"suggested_bucket": LIKELY_KEEP, "confidence": 0.4, "reason": "maybe"}
    assert classify(off, CFG, keep_prob=0.1, judge=low_keep).bucket == ASK
    # strong affinity still wins over a judge cut
    a2 = _feat(affinity="A2", engagement_kinds={"like": 1})
    cut = {"suggested_bucket": LIKELY_CUT, "confidence": 0.95, "reason": "noise"}
    assert classify(a2, CFG, keep_prob=0.2, judge=cut).bucket == PROTECT


def test_locked_private_accounts_route_to_likely_cut() -> None:
    locked = _feat(protected=True, archetype="builder_researcher", pillars={"space": 0.6})
    v = classify(locked, CFG, keep_prob=0.95)
    assert v.bucket == LIKELY_CUT
    assert "private/protected" in v.reason
    assert "protected" in v.flags
    # unless strong personal affinity or known identity
    assert classify(_feat(protected=True, affinity="A2"), CFG, 0.5).bucket == PROTECT
    assert classify(_feat(protected=True, known_identity=True), CFG, 0.5).bucket == PROTECT
    # a judge Protect verdict does not override the locked-account rule
    jp = {"suggested_bucket": PROTECT, "confidence": 0.95, "reason": "x"}
    assert classify(locked, CFG, 0.9, judge=jp).bucket == LIKELY_CUT
    # configurable off
    cfg_off = load_config()
    cfg_off.policy["protected_account_cut"] = False
    assert classify(locked, cfg_off, keep_prob=0.95).bucket != LIKELY_CUT


def test_account_switching_to_protected_updates_and_triggers_rule(
    store: Store, tmp_path: Path
) -> None:
    already = _user("5001", "locked_already", protected=True)
    switcher = _user("5002", "locks_later", protected=False)
    ingest_following(
        store,
        _snapshot(tmp_path, "following_2026-12-01.json", [already, switcher]),
        "2026-12-01T00:00:00Z",
    )
    # a later --account-posts ingest stamps "now" and carries no protected flag
    store.upsert_account(
        {"user_id": "5002", "username": "locks_later"},
        observed_at="2026-12-20T00:00:00Z",
        source="account_posts",
    )
    store.commit()
    feats = build_features(store, CFG)
    assert feats["5001"].protected is True
    assert classify(feats["5001"], CFG, 0.9).bucket == LIKELY_CUT
    assert feats["5002"].protected is False

    later = _user("5002", "locks_later", protected=True)
    ingest_following(
        store,
        _snapshot(tmp_path, "following_2026-12-15.json", [already, later]),
        "2026-12-15T00:00:00Z",
    )
    assert store.get_account("5002")["protected"] == 1
    feats = build_features(store, CFG)
    v = classify(feats["5002"], CFG, 0.9)
    assert feats["5002"].protected is True
    assert v.bucket == LIKELY_CUT and "private/protected" in v.reason

    # re-ingesting an older snapshot does not revert the newer locked state
    ingest_following(
        store,
        _snapshot(tmp_path, "following_2026-12-01.json", [already, switcher]),
        "2026-12-01T00:00:00Z",
    )
    assert store.get_account("5002")["protected"] == 1
