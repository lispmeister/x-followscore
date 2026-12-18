"""Single SQLite feature store keyed by ``user_id``.

Tables
------
``accounts``        latest known profile per account, merged across snapshots so
                    non-empty bios/metadata are never overwritten by blanks
``account_history`` every observed profile version (append-only)
``snapshots`` / ``snapshot_members``  following-list snapshots
``posts_index``     post id -> author, used to attribute quote-posts / replies
``engagements``     timestamped events: like, bookmark, repost, quote, reply, mention, dm
``readwise_saves``  one row per (canonical source, author) save, deduplicated
``decisions``       keep / cut / never_touch / known_identity history with waves
``judge_labels``    optional structured LLM-judge output
``scores``          per-run feature vectors, probabilities and buckets
``meta``            key/value metadata (schema version, live counts, runs)
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    user_id TEXT PRIMARY KEY,
    username TEXT,
    name TEXT,
    description TEXT,
    url TEXT,
    followers_count INTEGER,
    following_count INTEGER,
    post_count INTEGER,
    listed_count INTEGER,
    created_at TEXT,
    last_post_at TEXT,
    verified INTEGER,
    protected INTEGER,
    first_seen_at TEXT,
    last_seen_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_accounts_username ON accounts(username);

CREATE TABLE IF NOT EXISTS account_history (
    user_id TEXT NOT NULL,
    observed_at TEXT NOT NULL,
    username TEXT,
    name TEXT,
    description TEXT,
    url TEXT,
    followers_count INTEGER,
    following_count INTEGER,
    post_count INTEGER,
    source TEXT,
    PRIMARY KEY (user_id, observed_at, source)
);

CREATE TABLE IF NOT EXISTS snapshots (
    snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
    taken_at TEXT NOT NULL,
    source TEXT,
    member_count INTEGER NOT NULL,
    declared_count INTEGER
);

CREATE TABLE IF NOT EXISTS snapshot_members (
    snapshot_id INTEGER NOT NULL REFERENCES snapshots(snapshot_id),
    user_id TEXT NOT NULL,
    PRIMARY KEY (snapshot_id, user_id)
);

CREATE TABLE IF NOT EXISTS posts_index (
    post_id TEXT PRIMARY KEY,
    author_id TEXT,
    author_username TEXT
);

CREATE TABLE IF NOT EXISTS engagements (
    engagement_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT,
    username TEXT,
    kind TEXT NOT NULL,
    post_id TEXT,
    occurred_at TEXT,
    source TEXT,
    UNIQUE (kind, post_id, source)
);
CREATE INDEX IF NOT EXISTS idx_eng_user ON engagements(user_id);

CREATE TABLE IF NOT EXISTS readwise_saves (
    save_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_key TEXT NOT NULL,
    origin TEXT NOT NULL,
    user_id TEXT,
    username TEXT,
    author_name TEXT,
    author_domain TEXT,
    saved_at TEXT,
    resolved_by TEXT,
    UNIQUE (source_key, origin)
);
CREATE INDEX IF NOT EXISTS idx_rw_user ON readwise_saves(user_id);

CREATE TABLE IF NOT EXISTS decisions (
    decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT,
    username TEXT,
    decision TEXT NOT NULL,
    decided_at TEXT,
    wave TEXT,
    note TEXT,
    UNIQUE (user_id, username, decision, decided_at)
);

CREATE TABLE IF NOT EXISTS judge_labels (
    user_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    labels_json TEXT NOT NULL,
    reason TEXT,
    created_at TEXT,
    PRIMARY KEY (user_id, run_id)
);

CREATE TABLE IF NOT EXISTS scores (
    run_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    features_json TEXT,
    keep_prob REAL,
    bucket TEXT,
    reason TEXT,
    scored_at TEXT,
    PRIMARY KEY (run_id, user_id)
);

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);
"""

PROFILE_FIELDS = (
    "username",
    "name",
    "description",
    "url",
    "followers_count",
    "following_count",
    "post_count",
    "listed_count",
    "created_at",
    "last_post_at",
    "verified",
    "protected",
)


def utcnow() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


class Store:
    """Thin wrapper around a SQLite database."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        self.set_meta("schema_version", str(SCHEMA_VERSION))
        self.conn.commit()

    # -- lifecycle ---------------------------------------------------------
    def close(self) -> None:
        self.conn.commit()
        self.conn.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- meta --------------------------------------------------------------
    def set_meta(self, key: str, value: Any) -> None:
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, None if value is None else str(value)),
        )

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return default if row is None else row["value"]

    # -- accounts ----------------------------------------------------------
    def upsert_account(
        self, profile: dict[str, Any], observed_at: str | None = None, source: str = "unknown"
    ) -> str | None:
        """Merge a profile into ``accounts`` without losing known non-empty fields.

        A later observation with an empty bio never blanks a bio learned from an
        earlier snapshot. Every observation is also appended to
        ``account_history``.
        """
        uid = profile.get("user_id") or profile.get("id")
        if uid is None or str(uid).strip() == "":
            return None
        uid = str(uid)
        observed_at = observed_at or utcnow()
        clean: dict[str, Any] = {}
        for f in PROFILE_FIELDS:
            v = profile.get(f)
            if f == "username" and isinstance(v, str):
                v = v.lstrip("@").strip() or None
            if isinstance(v, bool):
                v = int(v)
            clean[f] = v
        existing = self.conn.execute("SELECT * FROM accounts WHERE user_id = ?", (uid,)).fetchone()
        if existing is None:
            cols = ["user_id", *PROFILE_FIELDS, "first_seen_at", "last_seen_at"]
            vals = [uid, *[clean[f] for f in PROFILE_FIELDS], observed_at, observed_at]
            self.conn.execute(
                f"INSERT INTO accounts({', '.join(cols)}) VALUES({', '.join('?' * len(cols))})",
                vals,
            )
        else:
            merged: dict[str, Any] = {}
            newer = observed_at >= (existing["last_seen_at"] or "")
            for f in PROFILE_FIELDS:
                new, old = clean[f], existing[f]
                if _blank(new):
                    merged[f] = old
                elif _blank(old) or newer:
                    merged[f] = new
                else:
                    merged[f] = old
            sets = ", ".join(f"{f} = ?" for f in PROFILE_FIELDS)
            self.conn.execute(
                f"UPDATE accounts SET {sets}, first_seen_at = ?, last_seen_at = ? "
                "WHERE user_id = ?",
                (
                    *[merged[f] for f in PROFILE_FIELDS],
                    min(existing["first_seen_at"] or observed_at, observed_at),
                    max(existing["last_seen_at"] or observed_at, observed_at),
                    uid,
                ),
            )
        self.conn.execute(
            "INSERT OR IGNORE INTO account_history(user_id, observed_at, username, name, "
            "description, url, followers_count, following_count, post_count, source) "
            "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                uid,
                observed_at,
                clean["username"],
                clean["name"],
                clean["description"],
                clean["url"],
                clean["followers_count"],
                clean["following_count"],
                clean["post_count"],
                source,
            ),
        )
        return uid

    def get_account(self, user_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM accounts WHERE user_id = ?", (str(user_id),)
        ).fetchone()
        return dict(row) if row else None

    def account_by_username(self, username: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM accounts WHERE lower(username) = lower(?) ORDER BY last_seen_at DESC",
            (username.lstrip("@"),),
        ).fetchone()
        return dict(row) if row else None

    def all_accounts(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM accounts")]

    def historical_profile(self, user_id: str) -> dict[str, Any]:
        """Best-known profile: latest merged row, backfilled from history if blank."""
        acct = self.get_account(user_id) or {"user_id": str(user_id)}
        if _blank(acct.get("description")):
            row = self.conn.execute(
                "SELECT description FROM account_history WHERE user_id = ? "
                "AND description IS NOT NULL AND trim(description) != '' "
                "ORDER BY observed_at DESC LIMIT 1",
                (str(user_id),),
            ).fetchone()
            if row:
                acct["description"] = row["description"]
        return acct

    # -- snapshots ---------------------------------------------------------
    def add_snapshot(
        self,
        member_ids: Iterable[str],
        taken_at: str,
        source: str = "following",
        declared_count: int | None = None,
    ) -> int:
        ids = sorted({str(m) for m in member_ids})
        cur = self.conn.execute(
            "INSERT INTO snapshots(taken_at, source, member_count, declared_count) "
            "VALUES(?, ?, ?, ?)",
            (taken_at, source, len(ids), declared_count),
        )
        sid = int(cur.lastrowid or 0)
        self.conn.executemany(
            "INSERT OR IGNORE INTO snapshot_members(snapshot_id, user_id) VALUES(?, ?)",
            [(sid, m) for m in ids],
        )
        self.conn.commit()
        return sid

    def latest_snapshot(self) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM snapshots ORDER BY taken_at DESC, snapshot_id DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row else None

    def snapshot_members(self, snapshot_id: int) -> set[str]:
        return {
            r["user_id"]
            for r in self.conn.execute(
                "SELECT user_id FROM snapshot_members WHERE snapshot_id = ?", (snapshot_id,)
            )
        }

    def current_following_ids(self) -> set[str]:
        snap = self.latest_snapshot()
        return self.snapshot_members(snap["snapshot_id"]) if snap else set()

    def ever_followed_ids(self) -> set[str]:
        return {
            r["user_id"] for r in self.conn.execute("SELECT DISTINCT user_id FROM snapshot_members")
        }

    # -- posts index -------------------------------------------------------
    def index_post(
        self, post_id: str | None, author_id: str | None, author_username: str | None = None
    ) -> None:
        if not post_id or (not author_id and not author_username):
            return
        self.conn.execute(
            "INSERT INTO posts_index(post_id, author_id, author_username) VALUES(?, ?, ?) "
            "ON CONFLICT(post_id) DO UPDATE SET "
            "author_id = COALESCE(posts_index.author_id, excluded.author_id), "
            "author_username = COALESCE(posts_index.author_username, excluded.author_username)",
            (str(post_id), str(author_id) if author_id else None, author_username),
        )

    def post_author(self, post_id: str) -> tuple[str | None, str | None] | None:
        row = self.conn.execute(
            "SELECT author_id, author_username FROM posts_index WHERE post_id = ?", (str(post_id),)
        ).fetchone()
        return (row["author_id"], row["author_username"]) if row else None

    # -- engagements -------------------------------------------------------
    def add_engagement(
        self,
        kind: str,
        *,
        user_id: str | None,
        username: str | None = None,
        post_id: str | None = None,
        occurred_at: str | None = None,
        source: str = "",
    ) -> bool:
        if user_id is None and username:
            acct = self.account_by_username(username)
            user_id = acct["user_id"] if acct else None
        if user_id is None and not username:
            return False
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO engagements"
            "(user_id, username, kind, post_id, occurred_at, source)"
            " VALUES(?, ?, ?, ?, ?, ?)",
            (
                str(user_id) if user_id is not None else None,
                username.lstrip("@").lower() if username else None,
                kind,
                str(post_id) if post_id else f"{kind}:{user_id or username}:{occurred_at}",
                occurred_at,
                source,
            ),
        )
        return cur.rowcount > 0

    def engagements(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM engagements")]

    # -- readwise ----------------------------------------------------------
    def add_readwise_save(
        self,
        source_key: str,
        origin: str,
        *,
        user_id: str | None = None,
        username: str | None = None,
        author_name: str | None = None,
        author_domain: str | None = None,
        saved_at: str | None = None,
        resolved_by: str | None = None,
    ) -> None:
        self.conn.execute(
            "INSERT INTO readwise_saves(source_key, origin, user_id, username, author_name, "
            "author_domain, saved_at, resolved_by) VALUES(?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(source_key, origin) DO UPDATE SET "
            "user_id = COALESCE(excluded.user_id, readwise_saves.user_id), "
            "username = COALESCE(excluded.username, readwise_saves.username), "
            "saved_at = MIN(COALESCE(readwise_saves.saved_at, excluded.saved_at), "
            "COALESCE(excluded.saved_at, readwise_saves.saved_at))",
            (
                source_key,
                origin,
                str(user_id) if user_id else None,
                username.lower() if username else None,
                author_name,
                author_domain,
                saved_at,
                resolved_by,
            ),
        )

    def readwise_saves(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM readwise_saves")]

    # -- decisions ---------------------------------------------------------
    def add_decision(
        self,
        decision: str,
        *,
        user_id: str | None,
        username: str | None = None,
        decided_at: str | None = None,
        wave: str | None = None,
        note: str | None = None,
    ) -> None:
        if user_id is None and username:
            acct = self.account_by_username(username)
            user_id = acct["user_id"] if acct else None
        self.conn.execute(
            "INSERT OR IGNORE INTO decisions(user_id, username, decision, decided_at, wave, note) "
            "VALUES(?, ?, ?, ?, ?, ?)",
            (
                str(user_id) if user_id is not None else None,
                username.lstrip("@").lower() if username else None,
                decision,
                decided_at,
                wave,
                note,
            ),
        )

    def decisions(self) -> list[dict[str, Any]]:
        return [
            dict(r)
            for r in self.conn.execute(
                "SELECT * FROM decisions ORDER BY COALESCE(decided_at, ''), decision_id"
            )
        ]

    # -- judge / scores ----------------------------------------------------
    def save_judge_label(
        self, user_id: str, run_id: str, labels: dict[str, Any], reason: str | None
    ) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO judge_labels(user_id, run_id, labels_json, reason, created_at) "
            "VALUES(?, ?, ?, ?, ?)",
            (str(user_id), run_id, json.dumps(labels, sort_keys=True), reason, utcnow()),
        )

    def judge_labels(self, run_id: str | None = None) -> dict[str, dict[str, Any]]:
        if run_id is None:
            rows = self.conn.execute("SELECT * FROM judge_labels ORDER BY created_at")
        else:
            rows = self.conn.execute("SELECT * FROM judge_labels WHERE run_id = ?", (run_id,))
        out: dict[str, dict[str, Any]] = {}
        for r in rows:
            labels = json.loads(r["labels_json"])
            labels.setdefault("reason", r["reason"])
            out[r["user_id"]] = labels
        return out

    def save_score(
        self,
        run_id: str,
        user_id: str,
        features: dict[str, Any],
        keep_prob: float | None,
        bucket: str,
        reason: str,
    ) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO scores(run_id, user_id, features_json, keep_prob, bucket, "
            "reason, scored_at) VALUES(?, ?, ?, ?, ?, ?, ?)",
            (
                run_id,
                str(user_id),
                json.dumps(features, sort_keys=True),
                keep_prob,
                bucket,
                reason,
                utcnow(),
            ),
        )

    def scores(self, run_id: str) -> list[dict[str, Any]]:
        out = []
        for r in self.conn.execute("SELECT * FROM scores WHERE run_id = ?", (run_id,)):
            d = dict(r)
            d["features"] = json.loads(d.pop("features_json") or "{}")
            out.append(d)
        return out

    def latest_run_id(self) -> str | None:
        return self.get_meta("latest_run_id")

    def commit(self) -> None:
        self.conn.commit()

    def table_counts(self) -> dict[str, int]:
        tables = [
            "accounts",
            "account_history",
            "snapshots",
            "snapshot_members",
            "posts_index",
            "engagements",
            "readwise_saves",
            "decisions",
            "judge_labels",
            "scores",
            "meta",
        ]
        return {
            t: int(self.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in tables
        }
