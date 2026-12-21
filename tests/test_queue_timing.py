"""Offline queue timing checks with a fixed clock and invented accounts."""

import json
from datetime import UTC, datetime, timedelta
from random import Random

import pytest

from followscore.cli import main
from followscore.queue import budget, iso, mark_done, reserve_next
from followscore.store import Store

NOW = datetime(2026, 8, 1, 12, 0, tzinfo=UTC)
SECOND = timedelta(seconds=1)
MINUTE = timedelta(minutes=1)
A = "84001"


def enqueue(s):
    s.upsert_account({"id": A, "username": "sample_timer"})
    s.queue_add(A, "sample_timer", now=iso(NOW))


def test_expiry_and_reassignment_do_not_accept_stale_completion(tmp_path):
    path = tmp_path / "clock.db"
    with Store(path) as s:
        enqueue(s)
        _, first, expiry = reserve_next(s, {}, 1, NOW)
        deadline = NOW + 15 * MINUTE
        assert expiry == iso(deadline)
    with Store(path) as s:
        assert not reserve_next(s, {}, 1, deadline - SECOND)[1]
        _, second, _ = reserve_next(s, {}, 1, deadline)
        assert len(second) == 1
        with pytest.raises(ValueError, match="reservation"):
            mark_done(s, first[0], now=iso(deadline + SECOND))
        assert not s.queue_events() and not s.decisions()
        assert budget(s, {}, deadline + SECOND)["reserved"] == 1
        assert mark_done(s, second[0], now=iso(deadline + 2 * SECOND))
        assert len(s.queue_events()) == len(s.decisions()) == 1
        assert budget(s, {}, deadline + 3 * SECOND)["reserved"] == 0


def test_late_confirmed_action_counts_once_if_never_reassigned(store):
    enqueue(store)
    _, rows, _ = reserve_next(store, {}, 1, NOW)
    late = NOW + 16 * MINUTE
    assert budget(store, {}, late)["reserved"] == 0
    assert mark_done(store, rows[0], now=iso(late))
    assert mark_done(store, rows[0], now=iso(late + SECOND)) is None
    status = budget(store, {}, late + SECOND)
    assert status["unfollowed_last_15m"] == status["unfollowed_last_60m"] == 1
    assert status["allowed_now"] == 37


def test_cancel_reapprove_cannot_consume_replacement_reservation(store):
    enqueue(store)
    old = reserve_next(store, {}, 1, NOW)[1][0]
    assert store.queue_set_status(A, "removed", now=iso(NOW))
    enqueue(store)
    # Same second, same account and expiry, different approval.
    new = reserve_next(store, {}, 1, NOW)[1][0]
    with pytest.raises(ValueError, match="reservation"):
        mark_done(store, old, now=iso(NOW))
    assert mark_done(store, new, now=iso(NOW))


def test_cli_reissued_batch_requires_current_id(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FOLLOWSCORE_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("FOLLOWSCORE_CONFIG_DIR", raising=False)
    with Store(tmp_path / "followscore.db") as s:
        enqueue(s)
        old = reserve_next(s, {}, 1, datetime(2001, 1, 1, tzinfo=UTC))[1][0]
    assert main(["queue", "next", "--json"]) == 0
    batch = json.loads(capsys.readouterr().out)
    token = batch["reservation_id"]
    assert token == batch["accounts"][0]["reservation_id"] != old["reservation_id"]
    for options in ([], ["--reservation-id", old["reservation_id"]]):
        assert main(["queue", "done", A, *options, "--json"]) == 2
        assert "reservation ID" in capsys.readouterr().err
    assert main(["queue", "list", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["items"][0]["reservation_id"] == token
    assert main(["queue", "done", A, "--reservation-id", token, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["count"] == 1
    with Store(tmp_path / "followscore.db") as s:
        assert len(s.queue_events()) == len(s.decisions()) == 1
        assert s.reservation_id(A) is None


def test_mixed_batch_completion_rolls_back_all_targets(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FOLLOWSCORE_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("FOLLOWSCORE_CONFIG_DIR", raising=False)
    path = tmp_path / "followscore.db"
    with Store(path) as s:
        enqueue(s)
        s.upsert_account({"id": "84002", "username": "sample_second"})
        s.queue_add("84002", "sample_second", now=iso(NOW))
        first = reserve_next(s, {}, 1, NOW)[1][0]
        second = reserve_next(s, {}, 1, NOW)[1][0]
    assert (
        main(
            [
                "queue",
                "done",
                first["user_id"],
                second["user_id"],
                "--reservation-id",
                first["reservation_id"],
            ]
        )
        == 2
    )
    assert "reservation ID" in capsys.readouterr().err
    with Store(path) as s:
        assert s.queue_counts()["pending"] == 2
        assert len(s.active_reservations(iso(NOW))) == 2
        assert not s.decisions() and not s.queue_events()


def test_legacy_and_future_events_still_guard_the_budget(store):
    store.queue_add_event("unfollowed", occurred_at="Sat Aug 01 11:55:00 +0000 2026")
    store.queue_add_event("unfollowed", occurred_at=iso(NOW + MINUTE))
    store.conn.execute(
        "INSERT INTO unfollow_events(event_type, occurred_at) VALUES('rate_limited','now')"
    )
    store.queue_add_event("rate_limited", occurred_at="Sat Aug 01 11:57:00 +0000 2026")
    status = budget(store, {}, NOW)
    assert status["unfollowed_last_15m"] == status["unfollowed_last_60m"] == 2
    assert status["backoff_until"] == iso(NOW + 177 * MINUTE)


@pytest.mark.parametrize("backoff_left", [1, 11, 40])
def test_both_rolling_limits_and_backoff_wait_for_last_blocker(store, backoff_left):
    policy = {"execution": {"max_per_15m": 2, "max_per_hour": 4}}
    enqueue(store)
    for age in [36, 31, 8, 3]:
        store.queue_add_event("unfollowed", occurred_at=iso(NOW - age * MINUTE))
    store.queue_add_event("rate_limited", occurred_at=iso(NOW - (180 - backoff_left) * MINUTE))
    status = budget(store, policy, NOW)
    assert set(status["throttled_by"]) == {"max_per_15m", "max_per_hour", "rate_limit_backoff"}
    available = NOW + max(24, backoff_left) * MINUTE
    assert status["next_available_at"] == iso(available)
    assert not reserve_next(store, policy, 1, available - SECOND)[1]
    assert len(reserve_next(store, policy, 1, available)[1]) == 1


def test_reservations_and_events_match_independent_time_simulation():
    # Compare against a literal minute-by-minute count, including over-cap histories.
    rng = Random(859)
    for case in range(60):
        with Store(":memory:") as s:
            short, long = rng.randint(1, 5), rng.randint(3, 10)
            policy = {"execution": {"max_per_15m": short, "max_per_hour": long}}
            events = [rng.randint(-80, 0) for _ in range(rng.randint(0, 20))]
            for minute in events:
                s.queue_add_event("unfollowed", occurred_at=iso(NOW + minute * MINUTE))
            expiry = [rng.randint(1, 15) for _ in range(rng.randint(0, 5))]
            for i, minute in enumerate(expiry):
                uid = str(85000 + i)
                s.queue_add(uid, f"sample_{i}")
                s.reserve_accounts([uid], iso(NOW + minute * MINUTE))
            cooldown = rng.randint(-30, 30)
            s.queue_add_event("rate_limited", occurred_at=iso(NOW + (cooldown - 180) * MINUTE))

            slots = []
            for t in range(61):
                booked = sum(m > t for m in expiry)
                recent = sum(t - 15 < e <= t for e in events)
                hourly = sum(t - 60 < e <= t for e in events)
                available = max(0, min(short - recent, long - hourly) - booked)
                slots.append(available if t >= cooldown else 0)

            first = next(t for t, available in enumerate(slots) if available)
            result = budget(s, policy, NOW)
            assert result["allowed_now"] == slots[0], case
            assert result["next_available_at"] == (iso(NOW + first * MINUTE) if first else None), (
                case
            )
