"""Synthetic replay and permutation checks for identity and scoring."""

from datetime import UTC, datetime
from itertools import permutations
from random import Random

import pytest
from conftest import write_json

from followscore.config import load_config
from followscore.features import build_features, model_vector
from followscore.ingest import ingest_activity, ingest_dms, ingest_following, ingest_posts
from followscore.policy import classify
from followscore.store import Store

NOW = datetime(2026, 12, 1, tzinfo=UTC)
STAMP = NOW.isoformat()
A, B = "81001", "81002"
HANDLE = "synthetic_peer"
PROFILE = {"id": A, "username": HANDLE}


@pytest.mark.parametrize("post_id", [None, "8001"])
def test_dm_replay_after_identity_resolution(store, tmp_path, post_id):
    message = {"handle": "@" + HANDLE.upper(), "ts": STAMP, "post_id": post_id}
    dms = write_json(tmp_path / "events.json", [message])
    assert ingest_dms(store, dms) == 1
    original = store.engagements()[0]["engagement_id"]
    ingest_following(store, write_json(tmp_path / "following.json", [PROFILE]))
    assert ingest_dms(store, dms) == 0
    assert [(r["engagement_id"], r["user_id"]) for r in store.engagements()] == [(original, A)]
    features = build_features(store, load_config(tmp_path), now=NOW)[A]
    assert features.engagement_kinds == {"dm": 1}
    assert features.affinity == "A2"


@pytest.mark.parametrize("post_id", [None, "8030"])
def test_recipient_counts_independent_of_identity_import_order(tmp_path, post_id):
    # The same interaction arrives from two exports. B really is another recipient.
    common = {"ts": STAMP, "post_id": post_id}
    by_handle = write_json(tmp_path / "handles.json", [{**common, "handle": HANDLE}])
    by_id = write_json(tmp_path / "ids.json", [{**common, "user_id": u} for u in (A, B)])
    snap = write_json(tmp_path / "following.json", [PROFILE, {"id": B, "username": "alt_peer"}])
    operations = [(ingest_dms, by_handle), (ingest_dms, by_id), (ingest_following, snap)]
    for order in permutations(operations):
        with Store(":memory:") as s:
            for ingest, path in order:
                ingest(s, path)
            assert len(s.engagements()) == 2, order
            assert {e["user_id"] for e in s.engagements()} == {A, B}, order
            assert ingest_dms(s, by_handle) == ingest_dms(s, by_id) == 0


def test_ambiguous_snapshot_does_not_bind_pending_engagement(store, tmp_path):
    store.add_engagement("dm", user_id=None, username=HANDLE, occurred_at=STAMP)
    both = [PROFILE, {"id": B, "username": HANDLE.upper()}]
    ingest_following(store, write_json(tmp_path / "following.json", both))
    assert store.engagements()[0]["user_id"] is None
    assert all(f.affinity == "A0" for f in build_features(store, load_config(tmp_path)).values())


@pytest.mark.parametrize("post_id", [None, "7030"])
@pytest.mark.parametrize("explicit_handle", [True, False])
def test_replay_with_direct_identity_evidence(store, post_id, explicit_handle):
    kwargs = {"occurred_at": STAMP, "post_id": post_id, "source": "dm"}
    assert store.add_engagement("dm", user_id=None, username=HANDLE, **kwargs)
    if not explicit_handle:
        store.upsert_account(PROFILE)
    assert not store.add_engagement(
        "dm", user_id=A, username=HANDLE if explicit_handle else None, **kwargs
    )
    assert not store.add_engagement("dm", user_id=None, username=HANDLE, **kwargs)
    assert [r["user_id"] for r in store.engagements()] == [A]


@pytest.mark.parametrize("post_id", [None, "7031"])
def test_dm_replay_does_not_protect_new_handle_owner(store, tmp_path, post_id):
    snap = tmp_path / "following.json"
    original = {"handle": HANDLE, "ts": STAMP, "post_id": post_id}
    messages = write_json(tmp_path / "dms.json", [original])
    assert ingest_dms(store, messages) == 1
    assert store.add_engagement("dm", user_id=A, post_id=post_id, occurred_at=STAMP, source="dm")
    ingest_following(store, write_json(snap, [PROFILE]), "2026-10-01")
    renamed = [{"id": A, "username": "renamed_peer"}, {"id": B, "username": HANDLE}]
    ingest_following(store, write_json(snap, renamed), "2026-11-01")
    assert ingest_dms(store, messages) == 0
    feats = build_features(store, load_config(tmp_path), now=NOW)
    assert feats[A].engagement_kinds == {"dm": 1}
    assert feats[B].affinity == "A0"
    later = {**original, "ts": "2026-12-02", "post_id": "7032" if post_id else None}
    assert ingest_dms(store, write_json(messages, [later])) == 1
    assert {e["user_id"] for e in store.engagements()} == {A, B}


def test_activity_replay_keeps_recorded_author(store, tmp_path):
    snap = tmp_path / "following.json"
    ingest_following(store, write_json(snap, [PROFILE]), "2026-10-01")
    likes = write_json(
        tmp_path / "likes.json",
        [{"id": "7040", "author": {"username": HANDLE}, "text": "compiler notes"}],
    )
    assert ingest_activity(store, likes, "like")["recorded"] == 1
    renamed = [{"id": A, "username": "renamed_peer"}, {"id": B, "username": HANDLE}]
    ingest_following(store, write_json(snap, renamed), "2026-11-01")
    assert ingest_activity(store, likes, "like")["recorded"] == 0
    assert [e["user_id"] for e in store.engagements()] == [A]
    assert [p["user_id"] for p in store.account_posts()] == [A]


@pytest.mark.parametrize(
    ("kind", "post"),
    [
        ("mention", {"entities": {"mentions": [{"username": HANDLE}]}}),
        (
            "reply",
            {
                "text": f"@{HANDLE} notes",
                "referenced_tweets": [{"id": "9401", "type": "replied_to"}],
            },
        ),
        (
            "quote",
            {
                "entities": {"urls": [{"url": f"https://x.com/{HANDLE}/status/9401"}]},
                "referenced_tweets": [{"id": "9401", "type": "quoted"}],
            },
        ),
        (
            "repost",
            {
                "text": f"RT @{HANDLE}: notes",
                "entities": {"urls": [{"url": "https://x.com/old_fixture/status/9401"}]},
                "referenced_tweets": [{"id": "9401", "type": "retweeted"}],
            },
        ),
    ],
)
def test_post_interactions_stay_with_resolved_identity_after_rename(store, tmp_path, kind, post):
    posts = write_json(
        tmp_path / "posts.json",
        [{"id": "9400", "author_id": "80100", **post}],
    )
    assert ingest_posts(store, posts)[kind] == 1
    snap = tmp_path / "following.json"
    ingest_following(store, write_json(snap, [PROFILE]), "2026-10-01")
    assert ingest_posts(store, posts)[kind] == 0
    renamed = [{"id": A, "username": "renamed_peer"}, {"id": B, "username": HANDLE}]
    ingest_following(store, write_json(snap, renamed), "2026-11-01")
    assert ingest_posts(store, posts)[kind] == 0
    feats = build_features(store, load_config(tmp_path), now=NOW)
    assert feats[A].engagement_kinds == {kind: 1}
    assert feats[B].engagement_kinds == {}


def test_generated_cache_permutations_preserve_features_and_bucket(tmp_path):
    cfg = load_config(tmp_path)
    rng = Random(4961)
    topics = ("Linux", "plasma", "rockets", "compiler", "giveaways", "AI", "gardening")
    for case in range(24):
        texts = [
            " ".join(rng.choices(topics, k=rng.randint(1, 5))) for _ in range(rng.randint(1, 8))
        ]
        copies = texts * rng.randint(2, 6)
        rng.shuffle(copies)
        with Store(":memory:") as s:
            for uid, sample in ((A, texts), (B, copies)):
                s.upsert_account({"id": uid, "description": "Notes"})
                for i, text in enumerate(sample):
                    s.upsert_account_post(
                        f"{uid}-{i}",
                        uid,
                        text=text,
                        created_at=STAMP,
                        source="timeline" if uid == A else "bookmark",
                        is_repost=uid == B,
                    )
            feats = build_features(s, cfg, account_ids={A, B}, now=NOW)
            assert model_vector(feats[A], cfg) == pytest.approx(model_vector(feats[B], cfg)), case
            for prob in (None, 0.1, 0.5, 0.9):
                assert classify(feats[A], cfg, prob).bucket == classify(feats[B], cfg, prob).bucket
