"""Decision-time evidence, eligibility and leakage regression tests."""

from datetime import datetime

import pytest

from followscore.config import load_config
from followscore.evidence import reconstruct_history
from followscore.features import build_features, model_vector, training_rows
from followscore.ingest import ingest_raw_dir
from followscore.learning import audit
from followscore.queue import mark_done, reserve_next
from followscore.store import Store

DAY = "2025-03-01T10:00:00+00:00"
BEFORE = "2025-02-28T10:00:00+00:00"
AFTER = "2025-03-02T10:00:00+00:00"
A, B = "98111", "98112"


def account(s, uid=A, n=3):
    s.upsert_account(
        {
            "id": uid,
            "username": f"fixture_{uid}",
            "description": "Linux",
            "followers_count": 4,
            "last_post_at": AFTER,
        },
        BEFORE,
        source="following",
    )
    for i in range(n):
        s.upsert_account_post(uid + str(i), uid, text=f"note {i}", created_at=BEFORE)


def test_late_imports_cannot_rewrite_observed_evidence(store):
    cfg = load_config()
    account(store)
    store.add_snapshot([A], BEFORE)
    store.add_engagement("mention", user_id=A, occurred_at=BEFORE)
    store.add_readwise_save("fixture", "reader", user_id=A, saved_at=BEFORE)
    store.add_readwise_save("fixture", "dm", user_id=A, saved_at=BEFORE)
    store.add_decision("keep", user_id=A, decided_at=DAY, observed=True)
    rows, _, _, info = training_rows(store, cfg)
    assert info["observed"] == 1 and rows[0].readwise_saves == 1
    original = model_vector(rows[0], cfg)
    for stamp in (BEFORE, AFTER):
        store.add_engagement("like", user_id=A, occurred_at=stamp)
        store.add_readwise_save("fixture" + stamp, "reader", user_id=A, saved_at=stamp)
        store.upsert_account_post("p" + stamp, A, text="Linux compiler", created_at=stamp)
    store.add_decision("known_identity", user_id=A, decided_at=AFTER)
    store.upsert_account({"id": A, "followers_count": 600, "description": "new"}, AFTER)
    assert reconstruct_history(store.conn) == 0
    f = training_rows(store, cfg)[0][0]
    assert f.followers == 4 and f.description == "Linux" and f.cached_post_count == 3
    assert f.affinity == "A1" and not f.known_identity
    assert model_vector(f, cfg) == original
    assert model_vector(build_features(store, cfg)[A], cfg) != original


def test_reconstruction_excludes_future_and_undated_inputs(store):
    cfg = load_config()
    account(store)
    store.upsert_account({"id": A, "followers_count": 90, "description": "new"}, AFTER)
    for i, stamp in enumerate([None, "invalid", AFTER, "2025-03-01T06:00:00-05:00"]):
        store.add_engagement("like", user_id=A, post_id=str(i), occurred_at=stamp)
        store.add_readwise_save(str(i), "reader", user_id=A, saved_at=stamp)
        store.upsert_account_post(str(i), A, created_at=stamp, text="different")
    store.add_decision("known_identity", user_id=A, decided_at=AFTER)
    store.add_decision("approved_cut", user_id=A, decided_at=DAY)
    rows, labels, weights, info = training_rows(store, cfg, now=datetime.fromisoformat(DAY))
    f = rows[0]
    assert labels == [0] and weights == [1] and info["reconstructed"] == 1
    assert f.days_since_last_post == 1.0 and f.cached_post_count == 3
    assert not f.engagement_kinds and not f.known_identity and not f.readwise_saves
    assert f.followers == 4 and f.description == "Linux"
    assert training_rows(store, cfg, observed_only=True)[3]["excluded_reconstructed"] == 1


@pytest.mark.parametrize("n", [0, 1, 2])
def test_training_rejects_sparse_latest_label_without_resurrecting_old_keep(store, n):
    account(store)
    store.add_decision("keep", user_id=A, decided_at=DAY)
    store.conn.execute("DELETE FROM account_posts")
    account(store, n=n)
    store.add_decision("cut", user_id=A, decided_at=AFTER)
    rows, _, _, info = training_rows(store, load_config())
    assert not rows and info["insufficient_posts"] == 1 and info["superseded"] == 1


def test_audit_reconciles_every_exclusion(store):
    account(store)
    store.add_decision("keep", user_id=A, decided_at=DAY)
    store.add_decision("cut", user_id=A, decided_at=AFTER)
    store.add_decision("suggested", user_id=A, decided_at=AFTER)
    store.add_decision("cut", user_id="handle:fixture", decided_at=DAY)
    store.add_decision("cut", user_id=None, username="missing_fixture", decided_at=DAY)
    store.add_decision("keep", user_id=B, decided_at=DAY)
    store.add_decision("cut", user_id="21", decided_at=None)
    store.add_decision("cut", user_id="22", decided_at="2999-01-01")
    store.conn.execute(
        "INSERT INTO decisions(user_id,decision,decided_at) VALUES('23','keep',?)", (DAY,)
    )
    store.add_readwise_save("absent", "reader")
    report = audit(store, load_config())
    info = report["labels"]
    for k in (
        "negatives",
        "eligible",
        "missing_profile",
        "missing_evidence",
        "invalid_id",
        "unresolved",
        "undated",
        "future",
        "superseded",
        "non_labels",
    ):
        assert info[k] == 1, k
    assert (
        info["decision_rows"]
        == info["excluded"] + info["eligible"] + info["superseded"] + info["non_labels"]
    )
    assert report["missing_or_invalid_ids"]["readwise_saves"] == 1
    assert not report["ready_to_train"]


def test_tied_correction_updates_snapshot_and_is_idempotent(store):
    account(store)
    for kind in ("keep", "cut", "keep", "keep"):
        store.add_decision(kind, user_id=A, username="fixture_alias", decided_at=DAY)
    assert store.table_counts()["decision_evidence"] == 2
    assert training_rows(store, load_config())[1] == [1]
    assert not store.conn.execute("PRAGMA foreign_key_check").fetchall()


def test_raw_dir_defers_decisions_until_all_evidence_is_present(store, tmp_path):
    import json

    (tmp_path / "following_2025-01-01.json").write_text(
        json.dumps([{"id": A, "username": "fixture"}])
    )
    (tmp_path / "decisions.csv").write_text(f"user_id,date,status\n{A},2025-03-01,keep\n")
    (tmp_path / "timeline.json").write_text(
        json.dumps(
            [
                {"id": str(i + 1), "author_id": A, "created_at": BEFORE, "text": "fixture"}
                for i in range(3)
            ]
        )
    )
    (tmp_path / "dms.json").write_text(json.dumps([{"user_id": A, "ts": BEFORE}]))
    ingest_raw_dir(store, tmp_path)
    assert training_rows(store, load_config())[0][0].affinity == "A2"


def test_queue_completion_and_evidence_roll_back_together(tmp_path):
    path = tmp_path / "sample.db"
    with Store(path) as s:
        account(s)
        s.queue_add(A, "fixture_" + A)
        row = reserve_next(s, {}, 1)[1][0]
    with pytest.raises(RuntimeError), Store(path) as s:
        mark_done(s, row, now=DAY)
        assert s.table_counts()["decision_evidence"] == 1
        raise RuntimeError("interrupted")
    with Store(path) as s:
        assert s.table_counts()["decision_evidence"] == 0 and not s.decisions()
        assert mark_done(s, row, now=DAY)
        assert training_rows(s, load_config(), observed_only=True)[1] == [0]


def test_feed_diagnostics_require_timelines_and_cannot_move_model_vectors(store):
    cfg = load_config()
    account(store, n=0)
    store.add_snapshot([A], BEFORE)
    for source in ("like", "account_posts", "account_posts"):
        for i, text in enumerate(["hello https://example.invalid", "x" * 300, "note"]):
            store.upsert_account_post(
                A + str(i),
                A,
                created_at=f"2025-02-0{i + 1}",
                text=text,
                is_reply=i == 0,
                is_repost=i == 1,
                source=source,
            )
        f = build_features(store, cfg)[A]
        if source == "like":
            before = model_vector(f, cfg)
            assert f.timeline is None
        else:
            assert f.timeline == {
                "texts": 3,
                "reply_share": 1 / 3,
                "repost_share": 1 / 3,
                "link_share": 1 / 3,
                "over_280_share": 1 / 3,
                "sample_posts_per_day": 1.0,
            }
            assert model_vector(f, cfg) == before
    store.add_decision("keep", user_id=A, decided_at=DAY)
    assert training_rows(store, cfg)[0][0].timeline == f.timeline


def test_strict_dates_and_undated_events(store):
    account(store)
    assert store.add_decision("keep", user_id=A, decided_at="2024-99-31")
    assert store.table_counts()["decision_evidence"] == 0
    store.add_engagement("like", user_id=A)
    store.add_readwise_save("fixture", "dm", user_id=A)
    # Live observation proves these facts were present by the time of review.
    store.add_decision("keep", user_id=A, decided_at=DAY, observed=True)
    row = training_rows(store, load_config())[0][0]
    assert row.readwise_saves == 1 and row.engagement_kinds == {"like": 1}
    assert row.engagement_recency == 0 and row.save_recency == 0


def test_malformed_historical_rating_cannot_block_a_decision(store):
    account(store)
    store.save_judge_label(A, "legacy", {"evidence_id": "old", "confidence": float("nan")}, None)
    store.conn.execute("UPDATE judge_labels SET created_at=?", (BEFORE,))
    store.add_decision("keep", user_id=A, decided_at=DAY, observed=True)
    row = training_rows(store, load_config())[0][0]
    assert "confidence" not in row.prior_judge
