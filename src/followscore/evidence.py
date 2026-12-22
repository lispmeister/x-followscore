"""Freeze the account evidence available for an explicit decision.

A retrospective import can only reconstruct event time. Live decisions also
preserve undated facts already present when the decision was recorded.
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections import Counter
from datetime import UTC, datetime
from typing import Any

from .identity import valid_user_id

LABELS = ("keep", "cut", "approved_cut")
MIN_REVIEW_POSTS = 3


def parse_event_time(value: str) -> datetime | None:
    """Require a complete ISO or legacy timestamp for historical comparisons."""
    try:
        try:
            stamp = datetime.fromisoformat(value)
        except ValueError:
            stamp = datetime.strptime(value, "%a %b %d %H:%M:%S %z %Y")
        return stamp.astimezone(UTC) if stamp.tzinfo else stamp.replace(tzinfo=UTC)
    except (ValueError, TypeError, OverflowError):
        return None


def _profile_at(conn: sqlite3.Connection, uid: str, cutoff: datetime) -> dict[str, Any]:
    """Merge dated observations per field without consulting the current merged row."""
    profile = {}
    clocks = {}
    for row in conn.execute("SELECT * FROM account_history WHERE user_id=?", (uid,)):
        when = parse_event_time(row["observed_at"])
        if when is None or when > cutoff:
            continue
        for key in (
            "username",
            "name",
            "description",
            "url",
            "followers_count",
            "created_at",
            "last_post_at",
            "post_count",
            "protected",
        ):
            value = row[key]
            if value is None or not str(value).strip():
                continue
            if key in {"created_at", "last_post_at"}:
                date = parse_event_time(value)
                if date is None or date > cutoff:
                    continue
            authoritative = key in {"username", "protected"} and row["source"] == "following"
            clock = (authoritative, when)
            if key not in clocks or clock >= clocks[key]:
                clocks[key] = clock
                profile[key] = value
        profile["user_id"] = uid
    return profile


def capture_decision(
    conn: sqlite3.Connection,
    decision_id: int,
    uid: str | None,
    decided_at: str | None,
    *,
    observed: bool = False,
) -> None:
    """Snapshot raw inputs so future configurations can re-extract the same evidence."""
    if uid is None or not valid_user_id(uid) or not decided_at:
        return
    cutoff = parse_event_time(decided_at)
    if cutoff is None:
        return

    def available(stamp: str | None) -> bool:
        if not stamp:
            return observed
        parsed = parse_event_time(stamp)
        return parsed is not None and parsed <= cutoff

    profile = _profile_at(conn, uid, cutoff)
    posts = [
        dict(row)
        for row in conn.execute(
            "SELECT post_id, created_at, text, is_reply, is_repost, on_timeline FROM account_posts "
            "WHERE user_id=? ORDER BY COALESCE(created_at,'') DESC, post_id DESC",
            (uid,),
        )
        if available(row["created_at"])
    ]
    kinds = Counter()
    latest = None
    for kind, stamp in conn.execute(
        "SELECT kind, occurred_at FROM engagements WHERE user_id=?", (uid,)
    ):
        if not kind.endswith("_unresolved") and available(stamp):
            kinds[kind] += 1
            if stamp:
                latest = max(latest or "", parse_event_time(stamp).isoformat())

    sources = set()
    saved = None
    for key, stamp in conn.execute(
        "SELECT source_key, saved_at FROM readwise_saves WHERE user_id=?", (uid,)
    ):
        if available(stamp):
            sources.add(key)
            if stamp:
                saved = max(saved or "", parse_event_time(stamp).isoformat())

    known = any(
        available(r[0])
        for r in conn.execute(
            "SELECT decided_at FROM decisions WHERE user_id=? AND decision='known_identity'", (uid,)
        )
    )
    snapshot = {
        "profile": profile,
        "posts": posts,
        "engagement": {"kinds": dict(kinds), "last": latest},
        "saves": {"saves": len(sources), "last_saved_at": saved},
        "known_identity": known,
    }
    # Record at most the verdict already present. Later judgments must not be
    # evaluated as predictions of earlier human decisions.
    if observed:
        verdict = conn.execute(
            "SELECT labels_json FROM judge_labels WHERE user_id=? AND created_at<=? "
            "ORDER BY created_at DESC, rowid DESC LIMIT 1",
            (uid, cutoff.isoformat()),
        ).fetchone()
        if verdict:
            labels = json.loads(verdict[0])
            # A malformed legacy rating must not prevent a confirmed queue
            # completion from being logged.
            if isinstance(labels, dict) and isinstance(labels.get("evidence_id"), str):
                judge = {
                    "evidence_id": labels["evidence_id"],
                    "suggested_bucket": str(labels.get("suggested_bucket", "")),
                }
                for k in ("confidence", "topic_fit", "originality", "signal_to_noise"):
                    value = labels.get(k)
                    if type(value) in (float, int) and 0 <= value <= 1 and math.isfinite(value):
                        judge[k] = value
                snapshot["judge"] = judge
    conn.execute(
        "INSERT OR REPLACE INTO decision_evidence VALUES(?,?,?,?)",
        (
            decision_id,
            uid,
            "observed" if observed else "reconstructed",
            json.dumps(snapshot, allow_nan=False),
        ),
    )


def reconstruct_history(conn: sqlite3.Connection) -> int:
    """Rebuild only historical evidence, never rewrite a live observation."""
    before = conn.total_changes
    for row in conn.execute(
        "SELECT d.* FROM decisions d LEFT JOIN decision_evidence e USING(decision_id) "
        "WHERE e.origin IS NULL OR e.origin='reconstructed'"
    ).fetchall():
        if row["decision"] in LABELS:
            capture_decision(conn, row["decision_id"], row["user_id"], row["decided_at"])
    return conn.total_changes - before
