"""Offline unfollow queue and rate-limit log. Synthetic handles only."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from followscore.cli import main
from followscore.config import DEFAULT_POLICY
from followscore.queue import budget
from followscore.store import Store


def iso(dt: datetime) -> str:
    return dt.astimezone(UTC).replace(microsecond=0).isoformat()


NOW = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)


ACCOUNTS = {
    "101": "alice_systems",
    "102": "bob_physics",
    "103": "carol_promo",
}


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = tmp_path / "data"
    monkeypatch.setenv("FOLLOWSCORE_DATA_DIR", str(d))
    monkeypatch.delenv("FOLLOWSCORE_CONFIG_DIR", raising=False)
    d.mkdir()
    with Store(d / "followscore.db") as s:
        for uid, name in ACCOUNTS.items():
            s.upsert_account({"user_id": uid, "username": name})
    return d


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, dict]:
    code = main([*argv, "--json"])
    out = capsys.readouterr().out
    return code, json.loads(out)


def store_of(d: Path) -> Store:
    return Store(d / "followscore.db")


def seed_unfollows(d: Path, offsets_minutes: list[float], now: datetime = NOW) -> None:
    with store_of(d) as s:
        for i, off in enumerate(offsets_minutes):
            s.queue_add_event(
                "unfollowed",
                user_id=str(5000 + i),
                handle=f"seed_{i}",
                occurred_at=iso(now - timedelta(minutes=off)),
            )


def policy(**execution: float) -> dict:
    p = json.loads(json.dumps(DEFAULT_POLICY))
    p["execution"].update(execution)
    return p


def test_execution_defaults() -> None:
    assert DEFAULT_POLICY["execution"] == {
        "max_per_15m": 38,
        "max_per_hour": 100,
        "rate_limit_backoff_minutes": 180,
        "min_delay_seconds": 4,
        "max_delay_seconds": 12,
    }


def test_queue_tables_created_idempotently(data_dir: Path) -> None:
    for _ in range(2):
        with store_of(data_dir) as s:
            counts = s.table_counts()
    assert counts["unfollow_queue"] == 0
    assert counts["unfollow_events"] == 0


def test_queue_add_resolves_handles_and_ids(
    data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = run(capsys, "queue", "add", "@Alice_Systems", "102,carol_promo", "--note", "ok")
    assert code == 0
    assert out["queued"] == {"added": 3}
    code, listed = run(capsys, "queue", "list")
    assert {(r["user_id"], r["handle"]) for r in listed["items"]} == set(ACCOUNTS.items())
    assert all(r["note"] == "ok" and r["status"] == "pending" for r in listed["items"])
    # Re-adding is idempotent, including adding by the other identifier.
    _, again = run(capsys, "queue", "add", "101", "bob_physics")
    assert again["queued"] == {"already_pending": 2}


def test_queue_add_unknown_handle_and_from_file(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    txt = tmp_path / "approved.txt"
    txt.write_text("# approved batch\n@alice_systems\n\nbob_physics\n", encoding="utf-8")
    _, out = run(capsys, "queue", "add", "--from-file", str(txt))
    assert out["queued"] == {"added": 2}

    csv_file = tmp_path / "approved_list.txt"
    csv_file.write_text(
        "handle,reason\ncarol_promo,off-topic\nunknown_example,gone\n", encoding="utf-8"
    )
    _, out = run(capsys, "queue", "add", "--from-file", str(csv_file))
    assert out["queued"] == {"added": 2}
    _, listed = run(capsys, "queue", "list")
    by_handle = {r["handle"]: r for r in listed["items"]}
    assert len(by_handle) == 4
    assert by_handle["unknown_example"]["user_id"] is None
    # Unknown handles resolve to the same queue row later.
    _, done = run(capsys, "queue", "done", "@unknown_example")
    assert done["count"] == 1
    with store_of(data_dir) as s:
        assert s.queue_counts()["done"] == 1


def test_queue_status_reports_budget(data_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, "queue", "add", "alice_systems", "bob_physics")
    code, st = run(capsys, "queue", "status")
    assert code == 0
    assert st["pending"] == 2 and st["done"] == 0
    assert st["unfollowed_last_15m"] == 0 and st["unfollowed_last_60m"] == 0
    assert st["allowed_now"] == 38
    assert st["backoff_active"] is False
    assert st["next_available_at"] is None


def test_queue_next_respects_15m_cap(data_dir: Path) -> None:
    with store_of(data_dir) as s:
        for uid, name in ACCOUNTS.items():
            s.queue_add(uid, name)
    seed_unfollows(data_dir, [1, 5, 10])
    with store_of(data_dir) as s:
        b = budget(s, policy(max_per_15m=5), NOW)
        assert b["unfollowed_last_15m"] == 3
        assert b["allowed_now"] == 2
        # At the cap: nothing allowed, next slot when the oldest in-window event ages out.
        for off in (12, 14):
            s.queue_add_event("unfollowed", occurred_at=iso(NOW - timedelta(minutes=off)))
        b = budget(s, policy(max_per_15m=5), NOW)
        assert b["allowed_now"] == 0
        assert b["throttled_by"] == ["max_per_15m"]
        assert b["next_available_at"] == iso(NOW - timedelta(minutes=14) + timedelta(minutes=15))
        # 15 minutes after the oldest event, it leaves the window.
        later = NOW + timedelta(minutes=1, seconds=1)
        b = budget(s, policy(max_per_15m=5), later)
        assert b["allowed_now"] == 1


def test_queue_next_respects_hourly_cap(data_dir: Path) -> None:
    seed_unfollows(data_dir, [20, 30, 40, 50])  # outside 15m, inside 60m
    with store_of(data_dir) as s:
        b = budget(s, policy(max_per_hour=6), NOW)
        assert b["unfollowed_last_15m"] == 0
        assert b["unfollowed_last_60m"] == 4
        assert b["allowed_now"] == 2
        b = budget(s, policy(max_per_hour=4), NOW)
        assert b["allowed_now"] == 0
        assert b["throttled_by"] == ["max_per_hour"]
        assert b["next_available_at"] == iso(NOW - timedelta(minutes=50) + timedelta(minutes=60))


def test_queue_next_cli_limits_and_delays(
    data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run(capsys, "queue", "add", "alice_systems", "bob_physics", "carol_promo")
    _, out = run(capsys, "queue", "next", "--limit", "2")
    assert out["count"] == 2
    assert out["allowed_now"] == 38
    assert out["wait_until"] is None
    assert out["min_delay_seconds"] == 4 and out["max_delay_seconds"] == 12
    assert out["reserved_until"]
    _, rest = run(capsys, "queue", "next")
    assert rest["count"] == 1
    assert rest["allowed_now"] == 36
    assert rest["accounts"][0]["user_id"] not in {a["user_id"] for a in out["accounts"]}


def test_queue_done_logs_cut_decision(data_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, "queue", "add", "alice_systems", "bob_physics")
    code, out = run(capsys, "queue", "done", "@alice_systems")
    assert code == 0 and out["count"] == 1 and out["decisions_logged"] == 1
    code, out = run(capsys, "queue", "done", "102", "--no-decide")
    assert code == 0 and out["decisions_logged"] == 0
    with store_of(data_dir) as s:
        decisions = s.decisions()
        evidence = s.conn.execute("SELECT user_id,origin FROM decision_evidence").fetchall()
        assert [tuple(row) for row in evidence] == [("101", "observed")]
        events = s.queue_events("unfollowed")
        counts = s.queue_counts()
    assert [(d["user_id"], d["decision"]) for d in decisions] == [("101", "cut")]
    assert {e["handle"] for e in events} == {"alice_systems", "bob_physics"}
    assert counts["done"] == 2 and counts["pending"] == 0
    # Marking done twice does not double-count the log.
    _, out = run(capsys, "queue", "done", "alice_systems")
    assert out["count"] == 0 and out["not_pending"][0]["status"] == "done"
    _, st = run(capsys, "queue", "status")
    assert st["unfollowed_last_15m"] == 2 and st["allowed_now"] == 36
    # Unknown targets are reported.
    code, out = run(capsys, "queue", "done", "not_queued_example")
    assert code == 1 and out["not_in_queue"] == ["not_queued_example"]


def test_queue_rate_limit_blocks_next_until_backoff_expires(
    data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run(capsys, "queue", "add", "alice_systems")
    _, out = run(capsys, "queue", "rate-limit", "--detail", "rate limit toast")
    assert out["backoff_active"] is True and out["allowed_now"] == 0
    _, nxt = run(capsys, "queue", "next")
    assert nxt["accounts"] == [] and nxt["allowed_now"] == 0
    assert nxt["throttled_by"] == ["rate_limit_backoff"]
    assert nxt["wait_until"] == out["backoff_until"]

    with store_of(data_dir) as s:
        t = datetime.fromisoformat(s.queue_events("rate_limited")[0]["occurred_at"])
        before = budget(s, DEFAULT_POLICY, t + timedelta(minutes=179))
        after = budget(s, DEFAULT_POLICY, t + timedelta(minutes=180))
    assert before["allowed_now"] == 0 and before["backoff_active"] is True
    assert before["next_available_at"] == iso(t + timedelta(minutes=180))
    assert after["backoff_active"] is False and after["allowed_now"] == 38


def test_queue_remove(data_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run(capsys, "queue", "add", "alice_systems", "bob_physics")
    code, out = run(capsys, "queue", "remove", "@alice_systems")
    assert code == 0 and out["count"] == 1
    _, pending = run(capsys, "queue", "list")
    assert [r["handle"] for r in pending["items"]] == ["bob_physics"]
    _, every = run(capsys, "queue", "list", "--status", "all")
    assert {r["handle"]: r["status"] for r in every["items"]} == {
        "alice_systems": "removed",
        "bob_physics": "pending",
    }
    # Removing again fails softly; re-approving requeues.
    code, _ = run(capsys, "queue", "remove", "alice_systems")
    assert code == 1
    _, out = run(capsys, "queue", "add", "alice_systems")
    assert out["queued"] == {"requeued": 1}
    with store_of(data_dir) as s:
        assert s.decisions() == []
