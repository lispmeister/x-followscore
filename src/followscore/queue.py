"""Offline unfollow queue and rolling-window rate-limit log.

Pure SQLite state plus deterministic math. This module never contacts X, never
drives a browser, and holds no credentials: it only tells the caller (an agent
or a human working in the browser) which approved accounts may be unfollowed
right now and when the next slot opens.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from .ingest import parse_time
from .store import Store, utcnow

WINDOW_15M = timedelta(minutes=15)
WINDOW_60M = timedelta(minutes=60)
UNRESOLVED_PREFIX = "handle:"


def execution_policy(policy: dict[str, Any]) -> dict[str, Any]:
    """Return the execution limits with safe numeric types."""
    ex = dict(policy.get("execution") or {})
    return {
        "max_per_15m": int(ex.get("max_per_15m", 38)),
        "max_per_hour": int(ex.get("max_per_hour", 100)),
        "rate_limit_backoff_minutes": int(ex.get("rate_limit_backoff_minutes", 180)),
        "min_delay_seconds": float(ex.get("min_delay_seconds", 4)),
        "max_delay_seconds": float(ex.get("max_delay_seconds", 12)),
    }


def _now(now: datetime | None) -> datetime:
    return (now or datetime.now(UTC)).astimezone(UTC).replace(microsecond=0)


def iso(dt: datetime) -> str:
    return dt.astimezone(UTC).replace(microsecond=0).isoformat()


def resolve_target(store: Store, value: str) -> tuple[str | None, str | None]:
    """Resolve a handle or user id to ``(queue_key, handle)``.

    * numeric id -> that id (handle filled from ``accounts`` when known)
    * known handle -> the account's user id
    * unknown handle -> ``handle:<handle>`` so it can still be queued
    * a handle already queued under another key -> that existing key
    """
    clean = str(value).strip().lstrip("@").strip()
    if not clean:
        return None, None
    existing = store.queue_find(clean)
    if clean.isdigit():
        acct = store.get_account(clean)
        handle = acct["username"].lower() if acct and acct.get("username") else None
        if existing is None and handle:
            existing = store.queue_find(handle)
        if existing is not None:
            return existing["user_id"], existing["handle"] or handle
        return clean, handle
    handle = clean.lower()
    if existing is not None:
        return existing["user_id"], existing["handle"] or handle
    acct = store.account_by_username(handle)
    if acct:
        return str(acct["user_id"]), (acct.get("username") or handle).lower()
    return UNRESOLVED_PREFIX + handle, handle


def read_target_file(path: str | Path) -> list[str]:
    """Read handles/ids from a txt (one per line) or CSV file.

    CSV: uses a ``handle`` / ``username`` / ``screen_name`` / ``user_id`` / ``id``
    column when a header is present, otherwise the first column. Lines starting
    with ``#`` and blank lines are ignored.
    """
    import csv

    text = Path(path).read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        return []
    rows = list(csv.reader(lines))
    header = [c.strip().lower().lstrip("@") for c in rows[0]]
    col = None
    for name in ("handle", "username", "screen_name", "user_id", "id"):
        if name in header:
            col = header.index(name)
            break
    if col is not None:
        rows = rows[1:]
        idx = col
    else:
        idx = 0
    out: list[str] = []
    for row in rows:
        if idx < len(row):
            v = row[idx].strip()
            if v:
                out.extend(p.strip() for p in v.split(",") if p.strip())
    return out


def _window_slots(
    times: list[datetime], now: datetime, window: timedelta, cap: int
) -> tuple[int, datetime | None]:
    """Count events inside the rolling window and, when the cap is reached,
    the time at which a slot frees up."""
    # Events count while they are inside (now - window, now]; future-stamped ones
    # (clock skew) are counted too, so the budget errs on the safe side.
    inside = sorted(t for t in times if now - window < t)
    used = len(inside)
    if cap <= 0:
        return used, None
    if used < cap:
        return used, None
    # The event that must age out of the window for usage to drop below cap.
    frees = inside[used - cap] + window
    return used, frees


def budget(store: Store, policy: dict[str, Any], now: datetime | None = None) -> dict[str, Any]:
    """Compute the rolling-window unfollow budget at ``now``."""
    ex = execution_policy(policy)
    now = _now(now)
    done_times = [
        t
        for t in (parse_time(e["occurred_at"]) for e in store.queue_events("unfollowed"))
        if t is not None
    ]
    used_15, free_15 = _window_slots(done_times, now, WINDOW_15M, ex["max_per_15m"])
    used_60, free_60 = _window_slots(done_times, now, WINDOW_60M, ex["max_per_hour"])
    rem_15 = max(0, ex["max_per_15m"] - used_15)
    rem_60 = max(0, ex["max_per_hour"] - used_60)

    backoff_until: datetime | None = None
    rl_events = [
        (t, e)
        for e in store.queue_events("rate_limited")
        if (t := parse_time(e["occurred_at"])) is not None
    ]
    last_rl: dict[str, Any] | None = None
    if rl_events:
        t, e = max(rl_events, key=lambda x: x[0])
        last_rl = {"occurred_at": iso(t), "detail": e.get("detail")}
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
    note: str | None = None,
    now: str | None = None,
) -> dict[str, Any]:
    now = now or utcnow()
    uid = str(row["user_id"])
    real_uid = None if uid.startswith(UNRESOLVED_PREFIX) else uid
    store.queue_set_status(uid, "done", note=note, now=now)
    store.queue_add_event(
        "unfollowed", user_id=real_uid, handle=row.get("handle"), occurred_at=now, detail=note
    )
    if record_decision:
        store.add_decision(
            "cut",
            user_id=real_uid,
            username=row.get("handle"),
            decided_at=now,
            wave=now[:10],
            note=note or "unfollowed via followscore queue",
        )
    return public_row({**row, "status": "done", "updated_at": now})
