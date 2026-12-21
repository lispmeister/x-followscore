"""Single SQLite feature store keyed by ``user_id``.

Tables
------
``accounts``        latest known profile per account, merged across snapshots so
                    non-empty bios/metadata are never overwritten by blanks
``account_history`` every observed profile version (append-only)
``snapshots`` / ``snapshot_members``  following-list snapshots
``posts_index``     post id -> author, used to attribute quote-posts / replies
``account_posts``   authored/observed posts per account (primary content signal)
``engagements``     timestamped events: like, bookmark, repost, quote, reply, mention, dm
``readwise_saves``  one row per (canonical source, author) save, deduplicated
``decisions``       keep / cut / known_identity history with waves (legacy
                    never_touch rows may exist but are ignored by policy)
``judge_labels``    optional structured LLM-judge output
``scores``          per-run feature vectors, probabilities and buckets
``meta``            key/value metadata (schema version, live counts, runs)
``unfollow_queue``  explicitly approved unfollows awaiting browser execution
``unfollow_events`` log of executed unfollows and rate-limit / error events
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

SCHEMA_VERSION = 5

# Only ISO dates belong in the time index. Other inputs (including SQLite's
# non-deterministic 'now') stay available for the legacy parser in queue.budget.
EVENT_TIME_SQL = "julianday(CASE WHEN occurred_at GLOB '????-??-??*' THEN occurred_at END)"

ENGAGEMENTS_TABLE = """
CREATE TABLE IF NOT EXISTS engagements (
    engagement_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT,
    username TEXT,
    kind TEXT NOT NULL,
    post_id TEXT,
    occurred_at TEXT,
    source TEXT
)
"""

SCHEMA = f"""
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
CREATE INDEX IF NOT EXISTS idx_accounts_handle ON accounts(lower(username));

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
CREATE TABLE IF NOT EXISTS account_posts (
    post_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    created_at TEXT,
    text TEXT,
    is_repost INTEGER DEFAULT 0,
    is_reply INTEGER DEFAULT 0,
    is_quote INTEGER DEFAULT 0,
    metrics_json TEXT,
    source TEXT,
    ingested_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_account_posts_user ON account_posts(user_id);


{ENGAGEMENTS_TABLE};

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

CREATE TABLE IF NOT EXISTS score_runs (
    run_id TEXT PRIMARY KEY,
    metadata_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reviewed_accounts (
    run_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    PRIMARY KEY (run_id, user_id)
);

CREATE TABLE IF NOT EXISTS unfollow_queue (
    user_id TEXT PRIMARY KEY,
    handle TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    added_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    note TEXT,
    approved_by TEXT,
    reservation_count INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_unfollow_queue_handle ON unfollow_queue(handle);

CREATE TABLE IF NOT EXISTS queue_reservations (
    user_id TEXT PRIMARY KEY REFERENCES unfollow_queue(user_id),
    expires_at TEXT NOT NULL,
    reservation_id TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS unfollow_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    user_id TEXT,
    handle TEXT,
    occurred_at TEXT NOT NULL,
    detail TEXT
);
CREATE INDEX IF NOT EXISTS idx_unfollow_events_time ON unfollow_events(event_type, occurred_at);
CREATE INDEX IF NOT EXISTS idx_unfollow_events_utc
    ON unfollow_events(event_type, {EVENT_TIME_SQL});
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
        try:
            self.conn.execute("PRAGMA foreign_keys = ON")
            has_meta = self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'meta'"
            ).fetchone()
            if not has_meta or self._schema_version() < SCHEMA_VERSION:
                self._migrate()
        except BaseException:
            self.conn.close()
            raise

    def _schema_version(self) -> int:
        version = int(self.get_meta("schema_version") or 0)
        if version > SCHEMA_VERSION:
            raise ValueError(
                f"Database schema {version} is newer than supported ({SCHEMA_VERSION})"
            )
        return version

    def _migrate(self) -> None:
        with self.conn:
            # executescript commits any prior transaction, so start inside the script.
            self.conn.executescript("BEGIN IMMEDIATE;\n" + SCHEMA)
            # A different process may have upgraded while we waited for the lock.
            if self._schema_version() == SCHEMA_VERSION:
                return
            # SQLite cannot drop a table-level UNIQUE constraint in place.
            indexes = self.conn.execute("PRAGMA index_list(engagements)").fetchall()
            if any(row["origin"] == "u" for row in indexes):
                self.conn.execute("ALTER TABLE engagements RENAME TO engagements_old")
                self.conn.execute(ENGAGEMENTS_TABLE)
                self.conn.execute("INSERT INTO engagements SELECT * FROM engagements_old")
                self.conn.execute("DROP TABLE engagements_old")
            self.conn.execute("CREATE INDEX IF NOT EXISTS idx_eng_user ON engagements(user_id)")
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_eng_pending ON engagements(username) "
                "WHERE user_id IS NULL AND username IS NOT NULL"
            )
            self.conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_eng_recipient ON engagements("
                "kind, post_id, source, COALESCE('id:' || user_id, '@' || lower(username), ''))"
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_eng_handle_time ON engagements("
                "username, kind, source, occurred_at) WHERE username IS NOT NULL"
            )
            changes = self.conn.total_changes
            self.resolve_engagements()
            if self.conn.total_changes > changes and self.latest_run_id():
                self.invalidate_scores()
            columns = self.conn.execute("PRAGMA table_info(queue_reservations)")
            if "reservation_id" not in {r["name"] for r in columns}:
                self.conn.execute(
                    "ALTER TABLE queue_reservations ADD COLUMN reservation_id "
                    "TEXT NOT NULL DEFAULT ''"
                )
                self.conn.execute(
                    "UPDATE queue_reservations SET reservation_id = lower(hex(randomblob(16)))"
                )
            columns = self.conn.execute("PRAGMA table_info(unfollow_queue)")
            if "reservation_count" not in {r["name"] for r in columns}:
                self.conn.execute(
                    "ALTER TABLE unfollow_queue ADD COLUMN reservation_count "
                    "INTEGER NOT NULL DEFAULT 0"
                )
                self.conn.execute(
                    "UPDATE unfollow_queue SET reservation_count = 1 "
                    "WHERE user_id IN (SELECT user_id FROM queue_reservations)"
                )
            self.set_meta("schema_version", SCHEMA_VERSION)

    # -- lifecycle ---------------------------------------------------------
    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        try:
            if exc_type is None:
                self.conn.commit()
            else:
                self.conn.rollback()
        finally:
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
            latest_following = self._latest_following_observation(uid)
            for f in PROFILE_FIELDS:
                new, old = clean[f], existing[f]
                if _blank(new):
                    merged[f] = old
                elif f in {"username", "protected"} and (
                    source == "following" or latest_following is not None
                ):
                    # Activity exports may be undated or describe a previous owner.
                    # Following snapshots have their own authoritative chronology.
                    update = source == "following" and (
                        latest_following is None or observed_at >= latest_following
                    )
                    merged[f] = new if update or _blank(old) else old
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

    def _latest_following_observation(self, user_id: str) -> str | None:
        row = self.conn.execute(
            "SELECT MAX(observed_at) FROM account_history "
            "WHERE user_id = ? AND source = 'following'",
            (str(user_id),),
        ).fetchone()
        return row[0] if row and row[0] else None

    def get_account(self, user_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM accounts WHERE user_id = ?", (str(user_id),)
        ).fetchone()
        return dict(row) if row else None

    def account_by_username(self, username: str) -> dict[str, Any] | None:
        rows = self.conn.execute(
            "SELECT * FROM accounts WHERE lower(username) = lower(?) LIMIT 2",
            (username.lstrip("@"),),
        ).fetchall()
        return dict(rows[0]) if len(rows) == 1 else None

    def all_accounts(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM accounts")]

    def unique_handles(self) -> dict[str, str]:
        """Only resolve handle-only facts when exactly one account owns that name."""
        return dict(
            self.conn.execute(
                "SELECT lower(username), MIN(user_id) FROM accounts WHERE username IS NOT NULL "
                "GROUP BY lower(username) HAVING COUNT(*) = 1"
            )
        )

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
        self.resolve_engagements()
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

    # -- account posts -----------------------------------------------------
    def upsert_account_post(
        self,
        post_id: str | None,
        user_id: str | None,
        *,
        created_at: str | None = None,
        text: str | None = None,
        is_repost: bool = False,
        is_reply: bool = False,
        is_quote: bool = False,
        metrics: dict[str, Any] | None = None,
        source: str | None = None,
    ) -> bool:
        if not post_id or not user_id:
            return False
        clean_text = text.strip() if isinstance(text, str) else None
        if clean_text == "":
            clean_text = None
        metrics_json = (
            json.dumps(metrics, sort_keys=True) if isinstance(metrics, dict) and metrics else None
        )
        self.conn.execute(
            "INSERT INTO account_posts("
            "post_id, user_id, created_at, text, is_repost, is_reply, is_quote, "
            "metrics_json, source, ingested_at"
            ") VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(post_id) DO UPDATE SET "
            "user_id = COALESCE(NULLIF(account_posts.user_id, ''), excluded.user_id), "
            "created_at = COALESCE(account_posts.created_at, excluded.created_at), "
            "text = CASE WHEN excluded.text IS NOT NULL AND length(excluded.text) > "
            "COALESCE(length(account_posts.text), 0) "
            "THEN excluded.text ELSE account_posts.text END, "
            "is_repost = MAX(account_posts.is_repost, excluded.is_repost), "
            "is_reply = MAX(account_posts.is_reply, excluded.is_reply), "
            "is_quote = MAX(account_posts.is_quote, excluded.is_quote), "
            "metrics_json = COALESCE(excluded.metrics_json, account_posts.metrics_json), "
            "source = COALESCE(account_posts.source, excluded.source)",
            (
                str(post_id),
                str(user_id),
                created_at,
                clean_text,
                int(bool(is_repost)),
                int(bool(is_reply)),
                int(bool(is_quote)),
                metrics_json,
                source,
                utcnow(),
            ),
        )
        return True

    def account_posts(
        self, user_id: str | None = None, limit: int | None = None
    ) -> list[dict[str, Any]]:
        if user_id is not None:
            sql = (
                "SELECT * FROM account_posts WHERE user_id = ? "
                "ORDER BY COALESCE(created_at, '') DESC, post_id DESC"
            )
            params: tuple[Any, ...] = (str(user_id),)
        else:
            sql = "SELECT * FROM account_posts ORDER BY COALESCE(created_at, '') DESC, post_id DESC"
            params = ()
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        out: list[dict[str, Any]] = []
        for r in self.conn.execute(sql, params):
            d = dict(r)
            d["metrics"] = json.loads(d.pop("metrics_json") or "{}")
            d["is_repost"] = bool(d["is_repost"])
            d["is_reply"] = bool(d["is_reply"])
            d["is_quote"] = bool(d["is_quote"])
            out.append(d)
        return out

    def account_posts_by_user(
        self, user_ids: Iterable[str] | None = None
    ) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = {}
        if user_ids is not None:
            id_set = {str(u) for u in user_ids}
            if not id_set:
                return out
            rows = self.conn.execute(
                "SELECT * FROM account_posts ORDER BY COALESCE(created_at, '') DESC, post_id DESC"
            )
            for r in rows:
                uid = r["user_id"]
                if uid not in id_set:
                    continue
                d = dict(r)
                d["metrics"] = json.loads(d.pop("metrics_json") or "{}")
                d["is_repost"] = bool(d["is_repost"])
                d["is_reply"] = bool(d["is_reply"])
                d["is_quote"] = bool(d["is_quote"])
                out.setdefault(uid, []).append(d)
            return out
        for d in self.account_posts():
            out.setdefault(d["user_id"], []).append(d)
        return out

    # -- engagements -------------------------------------------------------
    def engagement_recipient(
        self, kind: str, username: str, post_id: str | None, occurred_at: str | None, source: str
    ) -> str | None:
        """On a handle-only replay, prefer the recipient recorded for this event."""
        handle = username.lstrip("@").lower()
        if post_id:
            match, params = "post_id = ?", (str(post_id),)
        else:
            match = "occurred_at IS ? AND post_id = kind || ':' || user_id || ':' || ?"
            params = (occurred_at, str(occurred_at))
        existing = self.conn.execute(
            "SELECT user_id FROM engagements WHERE user_id IS NOT NULL "
            "AND username = ? AND kind = ? AND source = ? AND " + match,
            (handle, kind, source, *params),
        ).fetchone()
        if existing:
            return existing["user_id"]
        account = self.account_by_username(handle)
        return account["user_id"] if account else None

    def resolve_engagements(self) -> None:
        """Bind handle-only events after a complete profile batch, skipping ambiguous names."""
        rows = self.conn.execute(
            "SELECT * FROM engagements WHERE user_id IS NULL AND username IS NOT NULL"
        ).fetchall()
        if rows:
            owners = self.unique_handles()
            for row in rows:
                if uid := owners.get(row["username"].lower()):
                    self._bind_engagement(row, uid)

    def _bind_engagement(self, row: sqlite3.Row, uid: str) -> None:
        post, kind, when = row["post_id"], row["kind"], row["occurred_at"]
        # Events without a source post used the original handle in their fallback key.
        if post == f"{kind}:{row['username']}:{when}":
            post = f"{kind}:{uid}:{when}"
        updated = self.conn.execute(
            "UPDATE OR IGNORE engagements SET user_id = ?, post_id = ? "
            "WHERE engagement_id = ? AND user_id IS NULL",
            (uid, post, row["engagement_id"]),
        )
        if not updated.rowcount:
            # Another export already recorded the same event with the resolved ID.
            if self._remember_handle(uid, row["username"], kind, post, row["source"]):
                self.conn.execute(
                    "DELETE FROM engagements WHERE engagement_id = ? AND user_id IS NULL",
                    (row["engagement_id"],),
                )

    def _remember_handle(self, uid: str, username: str, kind: str, post: str, source: str) -> bool:
        """Keep the original handle when a second export supplied only the ID."""
        return bool(
            self.conn.execute(
                "UPDATE engagements SET username = COALESCE(username, ?) "
                "WHERE user_id = ? AND kind = ? AND post_id = ? AND source = ?",
                (username, uid, kind, post, source),
            ).rowcount
        )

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
        username = username.lstrip("@").lower() if username else None
        if username and user_id is None:
            user_id = self.engagement_recipient(kind, username, post_id, occurred_at, source)
        if user_id is None and not username:
            return False
        # A direct library call may provide an ID before a full profile import.
        # Resolve only the matching event, never unrelated events for the handle.
        if user_id is not None:
            pending = self.conn.execute(
                "SELECT * FROM engagements WHERE user_id IS NULL AND username = "
                "COALESCE(?, (SELECT lower(username) FROM accounts WHERE user_id = ?)) "
                "AND kind = ? AND source = ? "
                "AND post_id = COALESCE(?, kind || ':' || username || ':' || ?)",
                (username, user_id, kind, source, post_id or None, str(occurred_at)),
            ).fetchone()
            if pending and (username or self.account_by_username(pending["username"])):
                self._bind_engagement(pending, user_id)
                return False
        post = str(post_id) if post_id else f"{kind}:{user_id or username}:{occurred_at}"
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO engagements"
            "(user_id, username, kind, post_id, occurred_at, source)"
            " VALUES(?, ?, ?, ?, ?, ?)",
            (
                str(user_id) if user_id is not None else None,
                username,
                kind,
                post,
                occurred_at,
                source,
            ),
        )
        if not cur.rowcount and username and user_id is not None:
            self._remember_handle(user_id, username, kind, post, source)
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
            rows = self.conn.execute("SELECT * FROM judge_labels ORDER BY created_at, rowid")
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

    def invalidate_scores(self) -> None:
        self.set_meta("scores_stale", "1")

    def save_run(self, run_id: str, metadata: dict[str, Any]) -> None:
        self.conn.execute(
            "INSERT INTO score_runs(run_id, metadata_json) VALUES(?, ?)",
            (run_id, json.dumps(metadata)),
        )
        self.set_meta("latest_run_id", run_id)
        self.set_meta("scores_stale", "0")

    def run_metadata(self, run_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT metadata_json FROM score_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def has_run(self, run_id: str) -> bool:
        return (
            self.conn.execute(
                "SELECT 1 FROM score_runs WHERE run_id = ? UNION ALL "
                "SELECT 1 FROM scores WHERE run_id = ? LIMIT 1",
                (run_id, run_id),
            ).fetchone()
            is not None
        )

    def mark_reviewed(self, user_id: str) -> None:
        run_id = self.latest_run_id()
        if run_id:
            self.conn.execute(
                "INSERT OR IGNORE INTO reviewed_accounts VALUES(?, ?)", (run_id, user_id)
            )

    def reviewed_ids(self, run_id: str) -> set[str]:
        return {
            row[0]
            for row in self.conn.execute(
                "SELECT user_id FROM reviewed_accounts WHERE run_id = ?", (run_id,)
            )
        }

    # -- unfollow queue & rate-limit log ---------------------------------
    def queue_find(self, key: str) -> dict[str, Any] | None:
        """Resolve handles from current profiles. IDs only match their own queue row."""
        key = str(key).strip()
        if not key.isdigit() and not key.startswith("handle:"):
            handle = key.removeprefix("@").lower()
            account = self.account_by_username(handle)
            key = account["user_id"] if account else "handle:" + handle
        row = self.conn.execute(
            "SELECT q.*, lower(a.username) AS current_handle FROM unfollow_queue q "
            "LEFT JOIN accounts a ON a.user_id = q.user_id WHERE q.user_id = ?",
            (key,),
        ).fetchone()
        return self._queue_row(row) if row else None

    def _queue_row(self, row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        current_handle = item.pop("current_handle")
        if item["status"] == "pending" and not item["user_id"].startswith("handle:"):
            item["handle"] = current_handle
        return item

    def queue_add(
        self,
        user_id: str,
        handle: str | None,
        *,
        note: str | None = None,
        approved_by: str | None = None,
        now: str | None = None,
    ) -> str:
        """Enqueue an approved account. Returns 'added', 'requeued' or 'already_pending'."""
        now = now or utcnow()
        user_id = str(user_id)
        handle = handle.lstrip("@").lower() if handle else None
        if handle and not user_id.startswith("handle:"):
            # Only a new explicit approval can supersede an unresolved placeholder.
            self.queue_set_status("handle:" + handle, "removed", now=now)
        existing = self.conn.execute(
            "SELECT status FROM unfollow_queue WHERE user_id = ?", (str(user_id),)
        ).fetchone()
        if existing is None:
            self.conn.execute(
                "INSERT INTO unfollow_queue(user_id, handle, status, added_at, updated_at, "
                "note, approved_by) VALUES(?, ?, 'pending', ?, ?, ?, ?)",
                (str(user_id), handle, now, now, note, approved_by),
            )
            return "added"
        if existing["status"] == "pending":
            if note is not None or approved_by is not None:
                self.conn.execute(
                    "UPDATE unfollow_queue SET note = COALESCE(?, note), "
                    "approved_by = COALESCE(?, approved_by), handle = COALESCE(?, handle), "
                    "updated_at = ? WHERE user_id = ?",
                    (note, approved_by, handle, now, str(user_id)),
                )
            return "already_pending"
        self.conn.execute(
            "UPDATE unfollow_queue SET status = 'pending', handle = COALESCE(?, handle), "
            "added_at = ?, updated_at = ?, note = COALESCE(?, note), "
            "approved_by = COALESCE(?, approved_by) WHERE user_id = ?",
            (handle, now, now, note, approved_by, str(user_id)),
        )
        return "requeued"

    def queue_list(self, status: str | None = "pending") -> list[dict[str, Any]]:
        selected = status if status not in (None, "all") else None
        rows = self.conn.execute(
            "SELECT q.*, lower(a.username) AS current_handle, r.reservation_id, r.expires_at "
            "FROM unfollow_queue q LEFT JOIN accounts a ON a.user_id = q.user_id "
            "LEFT JOIN queue_reservations r ON r.user_id = q.user_id "
            "WHERE (? IS NULL OR q.status = ?) ORDER BY q.added_at, q.user_id",
            (selected, selected),
        )
        return [self._queue_row(r) for r in rows]

    def queue_counts(self) -> dict[str, int]:
        counts = {"pending": 0, "done": 0, "skipped": 0, "removed": 0}
        for r in self.conn.execute(
            "SELECT status, COUNT(*) AS n FROM unfollow_queue GROUP BY status"
        ):
            counts[r["status"]] = int(r["n"])
        return counts

    def queue_set_status(
        self, user_id: str, status: str, *, note: str | None = None, now: str | None = None
    ) -> bool:
        changed = self.conn.execute(
            "UPDATE unfollow_queue SET status = ?, updated_at = ?, note = COALESCE(?, note), "
            "handle = COALESCE((SELECT lower(username) FROM accounts WHERE user_id = ?), handle) "
            "WHERE user_id = ? AND status = 'pending'",
            (status, now or utcnow(), note, user_id, user_id),
        ).rowcount
        if changed:
            self.conn.execute("DELETE FROM queue_reservations WHERE user_id = ?", (user_id,))
        return bool(changed)

    def active_reservations(self, now: str) -> dict[str, str]:
        return dict(
            self.conn.execute(
                "SELECT user_id, expires_at FROM queue_reservations WHERE expires_at > ?", (now,)
            )
        )

    def reserve_accounts(self, ids: Iterable[str], expires_at: str) -> str:
        reservation_id = uuid4().hex
        ids = list(ids)
        self.conn.executemany(
            "UPDATE unfollow_queue SET reservation_count = reservation_count + 1 WHERE user_id = ?",
            [(uid,) for uid in ids],
        )
        self.conn.executemany(
            "INSERT OR REPLACE INTO queue_reservations(user_id, expires_at, reservation_id) "
            "VALUES (?, ?, ?)",
            [(uid, expires_at, reservation_id) for uid in ids],
        )
        return reservation_id

    def reservation_id(self, uid: str) -> str | None:
        row = self.conn.execute(
            "SELECT reservation_id FROM queue_reservations WHERE user_id = ?", (uid,)
        ).fetchone()
        return row[0] if row else None

    def queue_add_event(
        self,
        event_type: str,
        *,
        user_id: str | None = None,
        handle: str | None = None,
        occurred_at: str | None = None,
        detail: str | None = None,
    ) -> None:
        self.conn.execute(
            "INSERT INTO unfollow_events(event_type, user_id, handle, occurred_at, detail) "
            "VALUES(?, ?, ?, ?, ?)",
            (event_type, user_id, handle, occurred_at or utcnow(), detail),
        )

    def budget_events(self, event_type: str, since: str | None = None) -> list[dict[str, Any]]:
        """Read only recent events, or the latest time including ties for a cooldown."""
        # Compare absolute times so offsets do not break chronological ordering.
        # Include the boundary for exact checks in Python and retain legacy time
        # formats that SQLite cannot parse.
        cutoff = (
            "julianday(?)"
            if since is not None
            else f"(SELECT MAX({EVENT_TIME_SQL}) FROM unfollow_events WHERE event_type = ?)"
        )
        rows = self.conn.execute(
            "SELECT occurred_at, detail FROM unfollow_events WHERE event_type = ? "
            f"AND {EVENT_TIME_SQL} >= {cutoff} UNION ALL "
            "SELECT occurred_at, detail FROM unfollow_events WHERE event_type = ? "
            f"AND {EVENT_TIME_SQL} IS NULL",
            (event_type, since if since is not None else event_type, event_type),
        )
        return [dict(r) for r in rows]

    def queue_events(self, event_type: str | None = None) -> list[dict[str, Any]]:
        if event_type is None:
            rows = self.conn.execute("SELECT * FROM unfollow_events ORDER BY occurred_at, id")
        else:
            rows = self.conn.execute(
                "SELECT * FROM unfollow_events WHERE event_type = ? ORDER BY occurred_at, id",
                (event_type,),
            )
        return [dict(r) for r in rows]

    def commit(self) -> None:
        self.conn.commit()

    def table_counts(self) -> dict[str, int]:
        tables = [
            "score_runs",
            "reviewed_accounts",
            "queue_reservations",
            "accounts",
            "account_history",
            "snapshots",
            "snapshot_members",
            "posts_index",
            "account_posts",
            "engagements",
            "readwise_saves",
            "decisions",
            "judge_labels",
            "scores",
            "meta",
            "unfollow_queue",
            "unfollow_events",
        ]
        return {
            t: int(self.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in tables
        }
