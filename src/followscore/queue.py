"""Offline unfollow queue and rolling-window rate-limit log.

Pure SQLite state plus deterministic math. This module never contacts X, never
drives a browser, and holds no credentials: it only tells the caller (an agent
or a human working in the browser) which approved accounts may be unfollowed
right now and when the next slot opens.
"""

from __future__ import annotations

import csv
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from .config import DEFAULT_POLICY
from .evidence import parse_event_time
from .identity import handle_token, identifier, valid_user_id
from .store import Store, utcnow

WINDOW_15M = timedelta(minutes=15)
WINDOW_60M = timedelta(minutes=60)
UNRESOLVED_PREFIX = "handle:"


def execution_policy(policy: dict[str, Any]) -> dict[str, Any]:
    """Return the execution limits with safe numeric types."""
    ex = policy.get("execution", {})
    if not isinstance(ex, dict):
        raise ValueError("execution must be a mapping")
    limits = {}
    for name, default in DEFAULT_POLICY["execution"].items():
        value = ex.get(name, default)
        try:
            number = float(value)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"Invalid execution limit {name}") from exc
        if isinstance(value, bool) or not math.isfinite(number) or number < 0:
            raise ValueError(f"Invalid execution limit {name}")
        if name.endswith("_seconds"):
            limits[name] = number
        elif number.is_integer():
            limits[name] = int(number)
        else:
            raise ValueError(f"Expected whole number for {name}")
    if limits["min_delay_seconds"] > limits["max_delay_seconds"]:
        raise ValueError("Execution delay range is reversed")
    return limits


def _now(now: datetime | None) -> datetime:
    return (now or datetime.now(UTC)).astimezone(UTC).replace(microsecond=0)


def iso(dt: datetime) -> str:
    return dt.astimezone(UTC).replace(microsecond=0).isoformat()


def resolve_target(store: Store, value: str) -> tuple[str | None, str | None]:
    """Resolve against current profiles, never against historical queue handles."""
    uid, handle = identifier(value)
    if uid:
        acct = store.get_account(uid)
        return uid, ((acct or {}).get("username") or "").lower() or None
    assert handle is not None
    acct = store.account_by_username(handle)
    if acct and not valid_user_id(acct["user_id"]):
        raise ValueError("Invalid user ID for queue target")
    return (acct["user_id"] if acct else UNRESOLVED_PREFIX + handle), handle


def read_target_file(path: str | Path, store: Store | None = None) -> list[str]:
    """Parse complete CSV records, including quoted multiline fields."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
        rows = [
            row
            for row in csv.reader(fh, strict=True)
            if row and any(cell.strip() for cell in row) and not row[0].strip().startswith("#")
        ]
    if not rows:
        return []
    header = [cell.strip().lower() for cell in rows[0]]
    ids = [i for i, cell in enumerate(header) if cell in {"user_id", "id"}]
    handles = [i for i, cell in enumerate(header) if cell in {"handle", "username", "screen_name"}]
    if len(ids) > 1 or len(handles) > 1:
        raise ValueError("Ambiguous approval columns")
    out = []
    for row in rows[1:] if ids or handles else rows:
        if not ids and not handles:
            token = row[0].strip()
        else:
            uid = row[ids[0]].strip() if ids and ids[0] < len(row) else ""
            name = row[handles[0]].strip() if handles and handles[0] < len(row) else ""
            if uid and not identifier(uid)[0]:
                raise ValueError("Expected a numeric user ID in the approval file")
            if uid and name:
                account = store.account_by_username(name) if store else None
                if not account or account["user_id"] != uid:
                    raise ValueError("Approval ID and handle must identify the same account")
            token = uid or handle_token(name)
        if token:
            identifier(token)  # A single cell is never a comma-separated approval list.
            out.append(token)
    return out


def _window_slots(
    times: list[datetime], now: datetime, window: timedelta, cap: int, leases: list[datetime]
) -> tuple[int, datetime | None]:
    """Count events inside the rolling window and, when the cap is reached,
    the time at which a slot frees up."""
    # Events count while they are inside (now - window, now]; future-stamped ones
    # (clock skew) are counted too, so the budget errs on the safe side.
    inside = sorted(t for t in times if now - window < t)
    used = len(inside)
    if cap <= 0 or used + len(leases) < cap:
        return used, None
    # A reservation frees its slot on expiry or turns into an actual event.
    releases = sorted([t + window for t in inside] + leases)
    frees = releases[len(releases) - cap]
    return used, frees


def budget(store: Store, policy: dict[str, Any], now: datetime | None = None) -> dict[str, Any]:
    """Read events, leases and totals from one snapshot without committing caller writes."""
    if store.conn.in_transaction:
        return _budget(store, policy, now)
    with store.conn:
        store.conn.execute("BEGIN")
        return _budget(store, policy, now)


def _budget(store: Store, policy: dict[str, Any], now: datetime | None) -> dict[str, Any]:
    ex = execution_policy(policy)
    now = _now(now)
    done_times = [
        t
        for e in store.budget_events("unfollowed", iso(now - WINDOW_60M))
        if (t := parse_event_time(e["occurred_at"])) is not None
    ]
    leases = [datetime.fromisoformat(t) for t in store.active_reservations(iso(now)).values()]
    used_15, free_15 = _window_slots(done_times, now, WINDOW_15M, ex["max_per_15m"], leases)
    used_60, free_60 = _window_slots(done_times, now, WINDOW_60M, ex["max_per_hour"], leases)
    rem_15 = max(0, ex["max_per_15m"] - used_15 - len(leases))
    rem_60 = max(0, ex["max_per_hour"] - used_60 - len(leases))

    backoff_until: datetime | None = None
    latest = None
    for event in store.budget_events("rate_limited"):
        stamp = parse_event_time(event["occurred_at"])
        if stamp is None:
            continue
        if latest is None or stamp > latest[0]:
            latest = (stamp, event["detail"])
        if event["stamp"] is not None:
            break
    last_rl: dict[str, Any] | None = None
    if latest:
        t, detail = latest
        last_rl = {"occurred_at": iso(t), "detail": detail}
        until = t + timedelta(minutes=ex["rate_limit_backoff_minutes"])
        if until > now:
            backoff_until = until

    allowed = min(rem_15, rem_60)
    blockers: list[datetime] = []
    reasons: list[str] = []
    if rem_15 == 0 and free_15 is not None:
        blockers.append(free_15)
        reasons.append("max_per_15m")
    if rem_60 == 0 and free_60 is not None:
        blockers.append(free_60)
        reasons.append("max_per_hour")
    if backoff_until is not None:
        allowed = 0
        blockers.append(backoff_until)
        reasons.append("rate_limit_backoff")
    if ex["max_per_15m"] <= 0 or ex["max_per_hour"] <= 0:
        allowed = 0
    next_at = max(blockers) if blockers and allowed == 0 else None
    counts = store.queue_counts()
    return {
        "now": iso(now),
        "reserved": len(leases),
        "pending": counts.get("pending", 0),
        "done": counts.get("done", 0),
        "removed": counts.get("removed", 0),
        "skipped": counts.get("skipped", 0),
        "unfollowed_last_15m": used_15,
        "unfollowed_last_60m": used_60,
        "remaining_15m": rem_15,
        "remaining_60m": rem_60,
        "allowed_now": allowed,
        "backoff_active": backoff_until is not None,
        "backoff_until": iso(backoff_until) if backoff_until else None,
        "last_rate_limited": last_rl,
        "throttled_by": reasons if allowed == 0 else [],
        "next_available_at": iso(next_at) if next_at else None,
        "limits": ex,
    }


def reserve_next(
    store: Store, policy: dict[str, Any], limit: int | None, now: datetime | None = None
) -> tuple[dict[str, Any], list[dict[str, Any]], str | None]:
    """Claim targets and rolling-window capacity. Commit before publishing the result."""
    if not store.conn.in_transaction:
        store.conn.execute("BEGIN IMMEDIATE")
    now = _now(now)
    status = budget(store, policy, now)
    count = status["allowed_now"]
    if limit is not None:
        count = min(count, max(0, limit))
    reserved = store.active_reservations(iso(now))
    rows = []
    if count:
        current = store.current_following_ids() if store.latest_snapshot() else None
        for item in store.queue_list():
            uid = item["user_id"]
            if uid in reserved or not valid_user_id(uid):
                continue
            handle = item["handle"]
            if current is not None and uid not in current:
                continue
            owner = store.account_by_username(handle) if handle else None
            if not owner or owner["user_id"] != uid:
                continue
            rows.append(public_row(item))
            if len(rows) == count:
                break
    expires_at = None
    if rows:
        expires_at = iso(now + WINDOW_15M)
        reservation_id = store.reserve_accounts([row["user_id"] for row in rows], expires_at)
        for row in rows:
            row["reservation_id"] = reservation_id
    return status, rows, expires_at


def public_row(row: dict[str, Any]) -> dict[str, Any]:
    uid = row["user_id"]
    return {
        "handle": row.get("handle"),
        "user_id": None if str(uid).startswith(UNRESOLVED_PREFIX) else uid,
        "status": row["status"],
        "added_at": row["added_at"],
        "updated_at": row["updated_at"],
        "note": row.get("note"),
        "approved_by": row.get("approved_by"),
    }


def mark_done(
    store: Store,
    row: dict[str, Any],
    *,
    record_decision: bool = True,
    reservation_id: str | None = None,
    note: str | None = None,
    now: str | None = None,
) -> dict[str, Any] | None:
    now = now or utcnow()
    uid = str(row["user_id"])
    if not store.conn.in_transaction:
        store.conn.execute("BEGIN IMMEDIATE")
    current = store.queue_by_id(uid)
    if not current or current["status"] != "pending":
        return None
    # Confirm a late action only if its batch has never been replaced. Legacy
    # callers without an ID can still complete the first reservation.
    supplied = reservation_id if reservation_id is not None else row.get("reservation_id")
    expected = store.reservation_id(uid)
    if supplied is not None:
        valid = supplied == expected
    else:
        valid = current["reservation_count"] == 0 or (
            current["reservation_count"] == 1 and expected is not None
        )
    if not valid:
        raise ValueError(f"Stale or missing reservation ID for {uid}. Check queue list.")
    real_uid = None if uid.startswith(UNRESOLVED_PREFIX) else uid
    if not store.queue_set_status(uid, "done", note=note, now=now):
        return None
    store.queue_add_event(
        "unfollowed", user_id=real_uid, handle=row.get("handle"), occurred_at=now, detail=note
    )
    if real_uid:
        store.mark_reviewed(real_uid)
    if record_decision:
        store.add_decision(
            "cut",
            user_id=real_uid,
            username=row.get("handle"),
            decided_at=now,
            observed=True,
            wave=now[:10],
            note=note or "unfollowed via followscore queue",
        )
    return public_row({**row, "status": "done", "updated_at": now})
