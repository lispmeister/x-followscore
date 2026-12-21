"""Queue regressions using only temporary synthetic accounts."""

import json
from datetime import UTC, datetime

import pytest

from followscore.cli import main
from followscore.queue import budget, iso, mark_done, reserve_next
from followscore.store import Store

A, B = "71011", "71012"
NOW = datetime(2026, 1, 1, 12, tzinfo=UTC)


@pytest.fixture
def database(tmp_path, monkeypatch):
    monkeypatch.setenv("FOLLOWSCORE_DATA_DIR", str(tmp_path))
    path = tmp_path / "followscore.db"
    with Store(path) as s:
        for uid, handle in ((A, "fixture_first"), (B, "fixture_next")):
            s.upsert_account({"id": uid, "username": handle})
            s.queue_add(uid, handle)
    return path


def test_plain_dispatch_includes_both_ids(database, capsys):
    assert main(["queue", "next"]) == 0
    output = capsys.readouterr().out
    with Store(database) as s:
        assert A in output and B in output and s.reservation_id(A) in output


def test_output_failure_reports_committed_dispatch(database, monkeypatch, capsys):
    import sys

    def broken_output(*args, **kwargs):
        raise BrokenPipeError()

    with monkeypatch.context() as patch:
        patch.setattr(sys.stdout, "write", broken_output)
        assert main(["queue", "next", "--json"]) == 2
    assert "transaction committed" in capsys.readouterr().err
    with Store(database) as s:
        assert s.reservation_id(A) and s.reservation_id(B)


def test_reassigned_handle_cannot_complete_sibling_in_same_batch(database, capsys):
    assert main(["queue", "next", "--json"]) == 0
    batch = json.loads(capsys.readouterr().out)
    assert batch["count"] == 2
    with Store(database) as s:
        s.upsert_account({"id": A, "username": "fixture_moved"}, source="following")
        s.upsert_account({"id": B, "username": "fixture_first"}, source="following")
    flags = ["--reservation-id", batch["reservation_id"], "--json"]
    assert main(["queue", "done", "@fixture_first", *flags]) == 2
    assert main(["queue", "done", A, *flags]) == 0
    with Store(database) as s:
        assert s.queue_find(B)["status"] == "pending"
        assert [d["user_id"] for d in s.decisions()] == [A]
        assert [e["user_id"] for e in s.queue_events()] == [A]


def test_nonnumeric_ids_never_redirect_to_another_account(database):
    path = database.parent / "invalid.json"
    path.write_text(json.dumps([{"id": "fixture_next", "username": "fixture_first"}]))
    assert main(["ingest", "--following", str(path)]) == 2
    with Store(database) as s:
        with pytest.raises(ValueError):
            s.queue_by_id("fixture_next")
        s.conn.execute("UPDATE accounts SET user_id='fixture_next' WHERE user_id=?", (A,))
        assert [r["user_id"] for r in reserve_next(s, {}, 2, NOW)[1]] == [B]
    assert main(["queue", "done", "@fixture_first"]) == 2


def test_legacy_completion_between_reapproval_and_dispatch(database):
    with Store(database) as s:
        for _ in range(2):
            reserve_next(s, {}, 2, NOW)
            s.queue_set_status(A, "removed")
            s.queue_add(A, "fixture_first")
    assert main(["queue", "done", A]) == 2
    with Store(database) as s:
        assert s.queue_counts()["pending"] == 2
        assert not s.decisions() and not s.queue_events()


def test_budget_reads_one_snapshot_during_completion(database, monkeypatch):
    policy = {"execution": {"max_per_15m": 1}}
    with Store(database) as s:
        s.conn.execute("PRAGMA journal_mode=WAL")
        row = reserve_next(s, policy, 1, NOW)[1][0]
    with Store(database) as s:
        original = s.active_reservations

        def interleave(now):
            with Store(database) as writer:
                assert mark_done(writer, row, now=iso(NOW))
            return original(now)

        monkeypatch.setattr(s, "active_reservations", interleave)
        status = budget(s, policy, NOW)
        assert (status["allowed_now"], status["reserved"], status["done"]) == (0, 1, 0)
    with Store(database) as s:
        assert budget(s, policy, NOW)["allowed_now"] == 0
        assert s.queue_counts()["done"] == 1


@pytest.mark.parametrize(
    "operation", [["add", "71013"], ["done", A], ["remove", A], ["rate-limit"], ["next"]]
)
def test_bad_policy_rolls_back_changes(database, operation):
    config = database.parent / "config"
    config.mkdir()
    (config / "policy.yaml").write_text("execution:\n  max_per_15m: oops\n")
    assert main(["queue", *operation, "--json"]) == 2
    with Store(database) as s:
        assert s.queue_counts()["pending"] == 2
        assert not s.queue_events() and not s.decisions()
        assert not s.active_reservations(iso(NOW))


def test_invalid_legacy_date_cannot_mask_active_cooldown(store):
    store.queue_add_event("rate_limited", occurred_at=iso(NOW))
    with pytest.raises(ValueError, match="timestamp"):
        store.queue_add_event("rate_limited", occurred_at="2026-02-30T12:00:00+00:00")
    assert len(store.queue_events()) == 1
    store.conn.execute(
        "INSERT INTO unfollow_events(event_type, occurred_at) "
        "VALUES('rate_limited', '2026-02-30T12:00:00+00:00')"
    )
    assert budget(store, {}, NOW)["allowed_now"] == 0
