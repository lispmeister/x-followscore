"""Synthetic end-to-end checks for identity, atomicity and scoring regressions."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Barrier

import numpy as np
import pytest

from followscore import cli
from followscore.config import DEFAULT_POLICY, load_config
from followscore.features import (
    AccountFeatures,
    affinity_tier,
    build_features,
    model_feature_names,
    model_vector,
    training_rows,
)
from followscore.ingest import (
    ingest_decisions,
    ingest_dms,
    ingest_following,
    ingest_posts,
    ingest_raw_dir,
)
from followscore.judge import parse_judge_response
from followscore.model import cross_validate
from followscore.policy import classify
from followscore.queue import budget, reserve_next
from followscore.store import Store

A, B = "801001", "801002"
FIRST, OTHER = "fixture_h1", "fixture_h2"
D1, D2 = "2021-08-03", "2021-08-04"


def account(uid=A, handle=FIRST, **extra):
    return {"id": uid, "username": handle, **extra}


def post(pid, author=A, text="notes about a quiet walk", **extra):
    return {"id": str(pid), "author_id": author, "text": text, **extra}


def write(path: Path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("FOLLOWSCORE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("FOLLOWSCORE_CONFIG_DIR", str(tmp_path / "config"))
    call("init", "--json")
    return tmp_path


def call(*args, expected=(0,)):
    out = io.StringIO()
    with redirect_stdout(out):
        code = cli.main(list(args))
    assert code in expected, (code, out.getvalue())
    return json.loads(out.getvalue()) if out.getvalue() else None


def db(root):
    return Store(root / "followscore.db")


def follow(root, *users, date=D1):
    path = write(root / f"following_{date}.json", list(users))
    call("ingest", "--following", path)


def seed_posts(root, uid=A):
    rows = [post(f"{uid}{i}", uid) for i in range(3)]
    call("ingest", "--account-posts", write(root / "account_posts.json", rows))


def seed_renamed(root):
    follow(root, account())
    call("queue", "add", A, "--json")
    follow(root, account(A, OTHER), account(B, FIRST), date=D2)


def test_csv_note_cannot_enqueue_a_second_account(tmp_path):
    follow(tmp_path, account(), account(B, OTHER))
    path = tmp_path / "approved.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerows([("handle", "reason"), (FIRST, "comparison\u2028" + OTHER)])
    with path.open(newline="", encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == 1
    call("queue", "add", "--from-file", str(path), "--json")
    rows = call("queue", "next", "--json")["accounts"]
    assert [r["user_id"] for r in rows] == [A]


def test_queue_never_dispatches_a_reassigned_handle(tmp_path):
    seed_renamed(tmp_path)
    with db(tmp_path) as store:
        assert store.queue_find(FIRST) is None
        assert store.queue_find("@" + OTHER)["user_id"] == A
    rows = call("queue", "next", "--json")["accounts"]
    assert [(r["user_id"], r["handle"]) for r in rows] == [(A, OTHER)]


def test_explicit_id_cannot_complete_another_account(tmp_path):
    seed_renamed(tmp_path)
    out = call("queue", "done", B, "--json", expected=(0, 1))
    assert out["count"] == 0, out["done"]


def test_numeric_handle_is_distinct_from_id(tmp_path):
    follow(tmp_path, account(A, B), account(B, OTHER))
    call("queue", "add", "@" + B, "--json")
    targets = call("queue", "next", "--json")["accounts"]
    assert [r["user_id"] for r in targets] == [A]


def test_failed_event_write_rolls_back_completion(tmp_path, monkeypatch):
    follow(tmp_path, account())
    call("queue", "add", A, "--json")

    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("synthetic event failure")

    with monkeypatch.context() as m:
        m.setattr(Store, "queue_add_event", fail)
        with pytest.raises(sqlite3.OperationalError):
            call("queue", "done", A, "--json")
    with db(tmp_path) as store:
        assert not store.queue_events()
        assert not store.decisions()
        assert store.queue_find(A)["status"] == "pending"


def test_dispatch_does_not_spend_last_slot_twice(tmp_path):
    follow(tmp_path, account(), account(B, OTHER))
    call("queue", "add", A, B, "--json")
    now = datetime.now(UTC).replace(microsecond=0)
    with db(tmp_path) as store:
        for i in range(37):
            store.queue_add_event("unfollowed", user_id=f"9{i:04}", occurred_at=now.isoformat())

    barrier = Barrier(2, timeout=5)

    def dispatch():
        with db(tmp_path) as store:
            barrier.wait()
            status, rows, _ = reserve_next(store, DEFAULT_POLICY, None, now)
            return status["allowed_now"], len(rows)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(dispatch) for _ in range(2)]
        assert sorted(f.result() for f in results) == [(0, 0), (1, 1)]

    with db(tmp_path) as store:
        status = budget(store, DEFAULT_POLICY, now)
        assert status["reserved"] == 1
        assert status["allowed_now"] == 0
        expires = now + timedelta(minutes=15)
        assert status["next_available_at"] == expires.isoformat()
        assert budget(store, DEFAULT_POLICY, expires)["allowed_now"] == 38


def test_concurrent_completion_logs_one_event(tmp_path, monkeypatch):
    follow(tmp_path, account())
    call("queue", "add", A, "--json")
    original = cli.mark_done

    def interleaved(*args, **kwargs):
        monkeypatch.setattr(cli, "mark_done", original)
        assert call("queue", "done", A, "--json")["count"] == 1
        return original(*args, **kwargs)

    monkeypatch.setattr(cli, "mark_done", interleaved)
    call("queue", "done", A, "--json", expected=(0, 1))
    with db(tmp_path) as s:
        assert len(s.queue_events("unfollowed")) == 1


def test_dm_recipients_are_distinct(tmp_path):
    follow(tmp_path, account(), account(B, OTHER))
    rows = [{"user_id": uid, "post_id": "3200", "ts": D1} for uid in (A, B)]
    with db(tmp_path) as s:
        ingest_dms(s, write(tmp_path / "dms.json", rows))
        assert {k: v.affinity for k, v in build_features(s, load_config()).items()} == {
            A: "A2",
            B: "A2",
        }


def test_mentions_are_distinct(tmp_path):
    follow(tmp_path, account(), account(B, OTHER))
    rows = [post(3210, "9090", entities={"mentions": [{"id": A}, {"id": B}]})]
    with db(tmp_path) as s:
        ingest_posts(s, write(tmp_path / "posts.json", rows))
        assert {e["user_id"] for e in s.engagements()} == {A, B}


def test_included_author_beats_reassigned_rt_handle(tmp_path):
    follow(tmp_path, account(), account(B, OTHER))
    payload = {
        "data": [
            post(
                3220,
                "9090",
                text=f"RT @{OTHER}: green",
                referenced_tweets=[{"type": "retweeted", "id": "3221"}],
            )
        ],
        "includes": {"tweets": [post(3221, A, "green")]},
    }
    with db(tmp_path) as s:
        ingest_posts(s, write(tmp_path / "posts.json", payload))
        assert s.post_author("3221")[0] == A
        assert [e["user_id"] for e in s.engagements() if e["kind"] == "repost"] == [A]


def test_quote_resolves_on_first_raw_import(tmp_path):
    raw = tmp_path / "raw"
    write(raw / "following.json", [account()])
    write(
        raw / "posts.json",
        [post(3230, "9090", referenced_tweets=[{"type": "quoted", "id": "3231"}])],
    )
    write(raw / "timeline.json", [post(3231)])
    with db(tmp_path) as s:
        ingest_raw_dir(s, raw)
        first = build_features(s, load_config())[A].affinity
        ingest_raw_dir(s, raw)
        second = build_features(s, load_config())[A].affinity
        assert (first, second) == ("A2", "A2")


def test_known_identity_jsonl_is_read_as_json(tmp_path):
    raw = tmp_path / "raw"
    write(raw / "following.json", [account(), account(B, OTHER)])
    rows = [{"handle": FIRST}, {"user_id": B}]
    (raw / "known_identity.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    with db(tmp_path) as s:
        result = ingest_raw_dir(s, raw)
        actual = {uid for uid, f in build_features(s, load_config()).items() if f.known_identity}
        assert actual == {A, B}, (result, actual)


def test_older_export_cannot_revert_newer_following_profile(tmp_path):
    raw = tmp_path / "raw"
    write(raw / "following.json", {"data": [account(protected=True)], "fetched_at": D2})
    write(
        raw / "account_posts.json",
        {
            "fetched_at": D1,
            "data": [post(3240, text="Linux compilers")],
            "includes": {"users": [account(A, OTHER, protected=False)]},
        },
    )
    with db(tmp_path) as s:
        ingest_raw_dir(s, raw)
        profile = s.get_account(A)
        assert (profile["username"], profile["protected"]) == (FIRST, 1)


def test_error_payload_cannot_replace_current_follows(tmp_path):
    follow(tmp_path, account())
    bad = write(tmp_path / "new.json", {"errors": [{"message": "no export"}]})
    with db(tmp_path) as s:
        with pytest.raises(ValueError):
            ingest_following(s, bad, taken_at=D2)
        assert s.current_following_ids() == {A}


def test_failure_mid_snapshot_leaves_profile_intact(tmp_path):
    follow(tmp_path, account(protected=False))
    bad = write(
        tmp_path / "new.json", [account(protected=True), account(B, OTHER, public_metrics=1)]
    )
    with pytest.raises(ValueError):
        with db(tmp_path) as s:
            ingest_following(s, bad, taken_at=D2)
    with db(tmp_path) as s:
        assert not s.get_account(A)["protected"]


def seed_train(root, n=2, *, signal=False):
    # Keep decisions are old and cut decisions are recent. Activation cases
    # also need a genuine signal to beat the constant prevalence baseline.
    rows = [account(str(820000 + n * 100 + i), f"test{n}person{i:03}") for i in range(2 * n)]
    follow(root, *rows, date="2014-08-03")
    now = datetime.now(UTC)
    with db(root) as s:
        for i, row in enumerate(rows):
            day = now - timedelta(days=3650 if i < n else 0)
            for j in range(3):
                s.upsert_account_post(
                    row["id"] + str(j),
                    row["id"],
                    text="Linux" if signal and i < n else f"fixture {j}",
                    created_at=day.isoformat(),
                )
            s.add_decision(
                "keep" if i < n else "cut", user_id=row["id"], decided_at=day.isoformat()
            )


def test_cold_start_agrees_with_doctor(tmp_path):
    seed_train(tmp_path)
    assert call("doctor", "--json")["cold_start"]
    call("train", "--json", expected=(0, 2))
    assert call("score", "--json")["cold_start"]


def test_cv_fits_the_same_recency_weights_as_train(tmp_path):
    seed_train(tmp_path, n=10)
    actual = call("train", "--json")["metrics"]
    cfg = load_config()
    with db(tmp_path) as s:
        rows, labels, weights, _ = training_rows(s, cfg)
    x = np.array([model_vector(f, cfg) for f in rows])
    expected = cross_validate(
        x, np.array(labels), model_feature_names(cfg), sample_weight=np.array(weights)
    )
    assert actual["oof_brier"] == pytest.approx(expected["oof_brier"], abs=1e-6)
    assert actual["raw_brier"] == pytest.approx(expected["raw_brier"], abs=1e-6)
    assert actual["raw_brier"] > 0.4  # unweighted predictions would give exactly 0.25


def test_same_run_id_cannot_keep_dropped_accounts(tmp_path):
    follow(tmp_path, account(), account(B, OTHER))
    call("score", "--run-id", "reused")
    follow(tmp_path, account(), date=D2)
    call("score", "--run-id", "reused", expected=(2,))
    with db(tmp_path) as store:
        assert {r["user_id"] for r in store.scores("reused")} == {A, B}
    first = call("score")
    second = call("score")
    assert first["run_id"] != second["run_id"]
    assert second["scored"] == 1


def test_report_for_old_run_uses_its_own_metadata(tmp_path):
    follow(tmp_path, account(), account(B, OTHER))
    call("score", "--run-id", "first", "--no-model")
    follow(tmp_path, account(), date=D2)
    call("score", "--run-id", "second")
    result = call("report", "--run-id", "first", "--json")
    report = Path(result["markdown"]).read_text()
    assert "Following: **2**" in report and "(2 remaining)" in report


def import_protect(root):
    follow(root, account(description="Linux"))
    seed_posts(root)
    assert call("score", "--run-id", "baseline")["buckets"] == {"Ask": 1}
    verdict = {
        "handle": FIRST,
        "suggested_bucket": "Protect",
        "confidence": 0.95,
        "topic_pillars": [],
        "archetype": "unknown",
        "affinity": "A0",
        "feed_cost": "low",
    }
    path = write(root / "verdict.json", {"results": [verdict]})
    assert call("judge-import", path, "--json")["imported"] == 1


def test_mock_does_not_replace_persisted_judge(tmp_path):
    import_protect(tmp_path)
    assert call("score", "--run-id", "genuine")["buckets"] == {"Protect": 1}
    call("score", "--run-id", "offline-test", "--judge", "mock")
    assert call("score", "--run-id", "normal")["buckets"] == {"Protect": 1}


def test_quickstart_batch_after_import_cannot_offer_newly_protected_account(tmp_path):
    import_protect(tmp_path)
    call("next-batch", "--json", expected=(2,))
    call("score")
    assert call("next-batch", "--json")["accounts"] == []


@pytest.mark.parametrize("confidence", [True, 40, "inf", -0.1, float("nan"), float("inf")])
def test_invalid_confidence_cannot_override_keep(confidence):
    row = AccountFeatures(A, FIRST, "Synthetic", "", 0, cached_post_count=3)
    raw = {
        "suggested_bucket": "Likely cut",
        "confidence": confidence,
        "topic_pillars": [],
        "archetype": "unknown",
        "affinity": "A0",
        "feed_cost": "low",
    }
    with pytest.raises(ValueError, match="confidence"):
        parse_judge_response({A: raw})
    # Legacy rows can reach policy without passing through the parser.
    verdict = classify(row, load_config(), keep_prob=0.95, judge=raw)
    assert verdict.bucket == "Likely keep"


def test_judging_targets_excluded_from_calibration(tmp_path):
    follow(tmp_path, account(description="Linux"))
    seed_posts(tmp_path)
    call("decide", "--keep", A, "--json")
    call("score")
    batch = call("judge-export", "--bucket", "Ask", "--format", "json")
    targets = {a["user_id"] for a in batch["accounts"]}
    examples = {a["user_id"] for a in batch["few_shots"]}
    assert targets == {A}
    assert targets.isdisjoint(examples)


def test_next_batch_can_advance_after_review(tmp_path):
    follow(tmp_path, account(), account(B, OTHER))
    seed_posts(tmp_path)
    seed_posts(tmp_path, B)
    call("score")
    first = call("next-batch", "--limit", "1", "--json")["accounts"][0]
    call("decide", "--keep", first["user_id"])
    second = call("next-batch", "--limit", "1", "--json")["accounts"][0]
    assert first["user_id"] != second["user_id"]
    assert call("next-batch", "--include-reviewed", "--json")["returned"] == 2
    assert call("score")["buckets"] == {"Likely cut": 2}
    assert call("next-batch", "--json")["returned"] == 2


def test_no_post_evidence_is_provisional(tmp_path):
    follow(tmp_path, account(description="giveaways"))
    score = call("score")
    assert call("needs-posts", "--json")["total_flagged"] == 1
    assert score["plan"]["confident_cuts"] == 0
    assert score["plan"]["unresolved"] == 1
    assert score["plan"]["projected_following"] == 1
    assert call("next-batch", "--json")["accounts"][0]["needs_posts"]


def test_unconfirmed_suggestion_is_not_a_user_decision(tmp_path):
    follow(tmp_path, account())
    path = tmp_path / "suggested_log.csv"
    path.write_text(f"date,handle,user_id,status\n{D1},{FIRST},{A},suggested\n")
    with db(tmp_path) as s:
        ingest_decisions(s, path)
        assert training_rows(s, load_config())[3]["negatives"] == 0


def test_intentional_empty_strong_kinds_respected():
    cfg = load_config()
    cfg.policy["affinity"]["strong_kinds"] = []
    assert affinity_tier(0, {"like"}, cfg) == "A1"


def test_default_pattern_does_not_match_word_prefix(tmp_path):
    follow(tmp_path, account())
    call(
        "ingest",
        "--account-posts",
        write(tmp_path / "posts.json", [post(3999, text="I saw the Rockettes dance on stage.")]),
    )
    with db(tmp_path) as s:
        f = build_features(s, load_config())[A]
        assert f.post_topic_hits == 0, f.top_pillars


def test_doctor_warns_when_explicit_private_config_missing(tmp_path):
    result = call("--config-dir", str(tmp_path / "typo"), "doctor", "--json")
    assert result["config"]["using_example_config"]
    assert result["config"]["example_files"] == ["interests", "policy"]


def test_v3_migration_preserves_ids_and_removes_old_unique_constraint(tmp_path):
    path = tmp_path / "legacy.db"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
        INSERT INTO meta VALUES ('schema_version', '3');
        CREATE TABLE engagements (
            engagement_id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT,
            username TEXT, kind TEXT NOT NULL, post_id TEXT, occurred_at TEXT, source TEXT,
            UNIQUE (kind, post_id, source)
        );
        CREATE INDEX idx_eng_user ON engagements(user_id);
    """)
    conn.execute("INSERT INTO engagements VALUES(42, ?, ?, 'dm', '3200', ?, 'dm')", (A, FIRST, D1))
    conn.commit()
    conn.close()
    with Store(path) as s:
        assert s.engagements()[0]["engagement_id"] == 42
        assert s.add_engagement("dm", user_id=B, post_id="3200", source="dm")
        assert not s.add_engagement("dm", user_id=A, post_id="3200", source="dm")
    with Store(path) as s:
        assert {e["user_id"] for e in s.engagements()} == {A, B}
        assert s.conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_failed_second_file_rolls_back_whole_cli_ingest(tmp_path):
    good = write(tmp_path / "first.json", [account()])
    bad = write(tmp_path / "second.json", {"data": [account(B, OTHER)], "following_count": 2})
    call("ingest", "--following", good, "--following", bad, expected=(2,))
    with db(tmp_path) as s:
        assert s.latest_snapshot() is None
        assert not s.all_accounts()
    follow(tmp_path)
    with db(tmp_path) as s:
        assert s.latest_snapshot()["member_count"] == 0


def test_dm_fallback_is_stable_across_order_and_file_boundaries(tmp_path):
    follow(tmp_path, account(), account(B, OTHER))
    rows = [{"user_id": uid, "ts": D1} for uid in (A, B)]
    with db(tmp_path) as s:
        for i, row in enumerate(rows):
            assert ingest_dms(s, write(tmp_path / f"part{i}.json", [row])) == 1
        assert ingest_dms(s, write(tmp_path / "again.json", rows[::-1])) == 0
        assert len(s.engagements()) == 2


def test_numeric_handle_in_decisions_and_judge_response(tmp_path):
    follow(tmp_path, account(A, B), account(B, OTHER))
    seed_posts(tmp_path)
    call("decide", "--known", "@" + B)
    path = write(tmp_path / "labels.json", [{"handle": B, "suggested_bucket": "Ask"}])
    call("judge-import", path)
    with db(tmp_path) as s:
        assert s.decisions()[0]["user_id"] == A
        assert set(s.judge_labels()) == {A}


def test_approval_file_rejects_mismatched_identifiers_and_multiple_handles(tmp_path):
    follow(tmp_path, account(), account(B, OTHER))
    path = tmp_path / "targets.csv"
    for bad in [f"{FIRST},{B}", f'"{FIRST},{OTHER}",']:
        path.write_text(f"handle,user_id\n{FIRST},{A}\n{bad}\n", encoding="utf-8")
        call("queue", "add", "--from-file", str(path), expected=(2,))
        assert call("queue", "status", "--json")["pending"] == 0


def test_reservations_release_on_done_and_remove(tmp_path):
    follow(tmp_path, account(), account(B, OTHER))
    call("queue", "add", A, B, "--json")
    assert call("queue", "next", "--json")["count"] == 2
    done = call("queue", "done", A, "--json")["status"]
    assert (done["allowed_now"], done["reserved"]) == (36, 1)
    removed = call("queue", "remove", B, "--json")["status"]
    assert (removed["allowed_now"], removed["reserved"]) == (37, 0)


def test_unknown_handle_requires_fresh_approval_and_can_be_cancelled(tmp_path):
    call("queue", "add", FIRST, OTHER, "--json")
    follow(tmp_path, account(), account(B, OTHER))
    assert call("queue", "next", "--json")["accounts"] == []
    assert call("queue", "remove", OTHER, "--json")["count"] == 1
    result = call("queue", "add", A, "--json")
    assert result["status"]["pending"] == 1
    assert call("queue", "next", "--json")["accounts"][0]["user_id"] == A


def test_reassigned_handle_does_not_cancel_original_id(tmp_path):
    seed_renamed(tmp_path)
    for token in (FIRST, B):
        result = call("queue", "remove", token, "--json", expected=(1,))
        assert not result["removed"]
    assert call("queue", "remove", A, "--json")["count"] == 1


def test_ambiguous_handle_is_held_even_if_an_id_is_approved(tmp_path):
    follow(tmp_path, account(), account(B, FIRST))
    call("queue", "add", A, "--json")
    assert call("queue", "next", "--json")["accounts"] == []
    call("decide", "--known", FIRST)
    with db(tmp_path) as store:
        assert not any(f.known_identity for f in build_features(store, load_config()).values())


def test_model_requires_enough_training_evidence_even_after_new_labels(tmp_path):
    seed_train(tmp_path, n=2, signal=True)
    call("train")
    seed_train(tmp_path, n=10, signal=True)
    assert call("doctor", "--json")["ready_to_train"]
    assert call("score")["cold_start"]
    call("train")
    assert not call("score")["cold_start"]
    model_path = tmp_path / "model.json"
    legacy = json.loads(model_path.read_text())
    del legacy["training_counts"]
    write(model_path, legacy)
    assert call("score")["cold_start"]


def test_report_keeps_training_metrics_and_mode_after_other_runs(tmp_path):
    seed_train(tmp_path, n=10, signal=True)
    brier = call("train")["metrics"]["oof_brier"]
    trained = call("score")["run_id"]
    call("score", "--no-model")
    result = call("report", "--run-id", trained)
    assert not result["cold_start"]
    assert f"oof_brier: {brier:.3f}" in Path(result["markdown"]).read_text()


def test_provisional_ask_cannot_be_backfilled(tmp_path):
    follow(tmp_path, account(description="Linux"))
    (tmp_path / "config" / "policy.yaml").write_text("target_following: 0\n")
    assert call("score")["plan"]["backfill_cuts"] == 0
    seed_posts(tmp_path)
    assert call("score")["plan"]["backfill_cuts"] == 1
