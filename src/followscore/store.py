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
``decision_evidence`` dated training inputs for each confirmed label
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
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from .evidence import LABELS, capture_decision, parse_event_time
from .identity import valid_user_id

SCHEMA_VERSION = 7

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
    protected INTEGER,
    verified INTEGER,
    listed_count INTEGER,
    created_at TEXT,
    last_post_at TEXT,
    source TEXT,
    PRIMARY KEY (user_id, observed_at, source)
);
CREATE INDEX IF NOT EXISTS idx_history_handle ON account_history(lower(username));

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
    author_username TEXT,
    inferred INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS pending_references (
    post_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    target_id TEXT NOT NULL,
    self_id TEXT,
    occurred_at TEXT,
    PRIMARY KEY (post_id, kind)
);
CREATE INDEX IF NOT EXISTS idx_pending_target ON pending_references(target_id);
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
    ingested_at TEXT,
    on_timeline INTEGER NOT NULL DEFAULT 0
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

CREATE INDEX IF NOT EXISTS idx_decisions_user ON decisions(user_id, decided_at);
CREATE TABLE IF NOT EXISTS decision_evidence (
    decision_id INTEGER PRIMARY KEY REFERENCES decisions(decision_id)
        ON UPDATE CASCADE ON DELETE CASCADE,
    user_id TEXT NOT NULL,
    origin TEXT NOT NULL CHECK(origin IN ('observed', 'reconstructed')),
    evidence_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS judge_exports (
    run_id TEXT PRIMARY KEY,
    targets_json TEXT NOT NULL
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
CREATE INDEX IF NOT EXISTS idx_queue_order ON unfollow_queue(status, added_at, user_id);

CREATE TABLE IF NOT EXISTS queue_totals (
    status TEXT PRIMARY KEY,
    n INTEGER NOT NULL
);
CREATE TRIGGER IF NOT EXISTS queue_insert AFTER INSERT ON unfollow_queue BEGIN
    INSERT INTO queue_totals VALUES(NEW.status, 1)
    ON CONFLICT(status) DO UPDATE SET n = n + 1;
END;
CREATE TRIGGER IF NOT EXISTS queue_delete AFTER DELETE ON unfollow_queue BEGIN
    UPDATE queue_totals SET n = n - 1 WHERE status = OLD.status;
END;
CREATE TRIGGER IF NOT EXISTS queue_status AFTER UPDATE OF status ON unfollow_queue
WHEN OLD.status != NEW.status BEGIN
    UPDATE queue_totals SET n = n - 1 WHERE status = OLD.status;
    INSERT INTO queue_totals VALUES(NEW.status, 1)
    ON CONFLICT(status) DO UPDATE SET n = n + 1;
END;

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


def copy_source(source: Path, target: sqlite3.Connection) -> None:
    source = source.resolve()
    if not source.is_file():
        raise ValueError("Source database does not exist")
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as conn:
        conn.backup(target)


class Store:
    """Thin wrapper around a SQLite database."""

    def __init__(self, path: str | Path, *, read_copy: bool = False):
        self.path = Path(path)
        if not read_copy and str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(":memory:" if read_copy else str(path))
        self.conn.row_factory = sqlite3.Row
        try:
            if read_copy:
                copy_source(self.path, self.conn)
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
            # Create after any table rebuild so the foreign key targets the live table.
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS engagement_aliases ("
                "engagement_id INTEGER REFERENCES engagements(engagement_id) ON DELETE CASCADE,"
                "username TEXT NOT NULL, PRIMARY KEY(username, engagement_id))"
            )
            if "on_timeline" not in {
                r["name"] for r in self.conn.execute("PRAGMA table_info(account_posts)")
            }:
                self.conn.execute(
                    "ALTER TABLE account_posts ADD COLUMN on_timeline INTEGER NOT NULL DEFAULT 0"
                )
                self.conn.execute(
                    "UPDATE account_posts SET on_timeline=1 WHERE source='account_posts'"
                )
            if "inferred" not in {
                r["name"] for r in self.conn.execute("PRAGMA table_info(posts_index)")
            }:
                # Earlier clients did not record provenance. Allow explicit IDs to repair them.
                self.conn.execute(
                    "ALTER TABLE posts_index ADD COLUMN inferred INTEGER NOT NULL DEFAULT 1"
                )
            history = {r["name"] for r in self.conn.execute("PRAGMA table_info(account_history)")}
            for field, sql_type in (
                ("protected", "INTEGER"),
                ("verified", "INTEGER"),
                ("listed_count", "INTEGER"),
                ("created_at", "TEXT"),
                ("last_post_at", "TEXT"),
            ):
                if field not in history:
                    self.conn.execute(f"ALTER TABLE account_history ADD COLUMN {field} {sql_type}")
            if "protected" not in history:
                # Earlier versions retained only the merged lock state.
                self.conn.execute(
                    "UPDATE account_history SET protected = (SELECT protected FROM accounts a "
                    "WHERE a.user_id = account_history.user_id) WHERE source = 'following' AND "
                    "(user_id,observed_at) IN (SELECT user_id, MAX(observed_at) "
                    "FROM account_history WHERE source='following' GROUP BY user_id)"
                )
            self.resolve_pending_identities()
            if previous := self.latest_run_id():
                if (self.run_metadata(previous) or {}).get("mock"):
                    self.set_meta("latest_report_id", previous)
                    self.set_meta("latest_run_id", None)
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
            self.conn.execute("DELETE FROM queue_totals")
            self.conn.execute(
                "INSERT INTO queue_totals SELECT status,COUNT(*) FROM unfollow_queue "
                "GROUP BY status"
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
        if not valid_user_id(uid):
            raise ValueError("Expected a numeric user ID in the account profile")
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
            # A sparse later snapshot says nothing about an absent field. Track
            # each field independently, preferring following data for identity.
            clocks = self._profile_clocks(uid)
            for f in PROFILE_FIELDS:
                new, old = clean[f], existing[f]
                last = clocks[f]
                if f in {"username", "protected"}:
                    following = clocks[f"following_{f}"]
                    if source == "following":
                        last = following
                    elif following is not None:
                        merged[f] = old
                        continue
                update = not _blank(new) and (_blank(old) or not last or observed_at >= last)
                merged[f] = new if update else old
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
        columns = ["user_id", "observed_at", "source", *PROFILE_FIELDS]
        values = [
            uid,
            observed_at,
            source,
            *(None if _blank(clean[f]) else clean[f] for f in PROFILE_FIELDS),
        ]
        updates = ", ".join(
            f"{f} = COALESCE(excluded.{f}, account_history.{f})" for f in PROFILE_FIELDS
        )
        self.conn.execute(
            f"INSERT INTO account_history({', '.join(columns)}) "
            f"VALUES({', '.join('?' * len(columns))}) ON CONFLICT(user_id, observed_at, source) "
            f"DO UPDATE SET {updates}",
            values,
        )
        return uid

    def _profile_clocks(self, uid: str) -> sqlite3.Row:
        clocks = [
            f"MAX(CASE WHEN {f} IS NOT NULL AND {f} != '' THEN observed_at END) AS {f}"
            for f in PROFILE_FIELDS
        ]
        clocks.extend(
            f"MAX(CASE WHEN source='following' AND {f} IS NOT NULL AND {f} != '' "
            f"THEN observed_at END) AS following_{f}"
            for f in ("username", "protected")
        )
        return self.conn.execute(
            f"SELECT {', '.join(clocks)} FROM account_history WHERE user_id = ?", (uid,)
        ).fetchone()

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

    def historical_handles(self) -> dict[str, str]:
        """Only names belonging to one ID across all recorded observations."""
        return dict(
            self.conn.execute(
                "SELECT handle, MIN(user_id) FROM ("
                "SELECT lower(username) AS handle, user_id FROM accounts UNION ALL "
                "SELECT lower(username), user_id FROM account_history"
                ") WHERE handle IS NOT NULL GROUP BY handle HAVING COUNT(DISTINCT user_id) = 1"
            )
        )

    def historical_owner(self, handle: str) -> str | None:
        """Resolve a single imported handle only if it has never changed hands."""
        handle = handle.lstrip("@").lower()
        owners = self.conn.execute(
            "SELECT user_id FROM accounts WHERE lower(username) = ? UNION "
            "SELECT user_id FROM account_history WHERE lower(username) = ? LIMIT 2",
            (handle, handle),
        ).fetchall()
        return owners[0][0] if len(owners) == 1 else None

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
        self.resolve_pending_identities()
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
        self,
        post_id: str | None,
        author_id: str | None,
        author_username: str | None = None,
        *,
        inferred: bool = False,
    ) -> None:
        if not post_id or (not author_id and not author_username):
            return
        pid = str(post_id)
        uid = str(author_id) if author_id else None
        weak = inferred or not uid
        updated = self.conn.execute(
            "INSERT INTO posts_index(post_id,author_id,author_username,inferred) VALUES(?,?,?,?) "
            "ON CONFLICT(post_id) DO UPDATE SET author_id=excluded.author_id, "
            "author_username=excluded.author_username, inferred=excluded.inferred "
            "WHERE excluded.author_id IS NOT NULL AND "
            "(posts_index.author_id IS NULL OR (posts_index.inferred AND NOT excluded.inferred))",
            (pid, uid, author_username, int(weak)),
        )
        if weak or not updated.rowcount:
            return

        # A post has one author. A timeline may supersede a URL-based guess
        # even when the like or bookmark arrived in a different invocation.
        self.conn.execute(
            "UPDATE account_posts SET user_id=? WHERE post_id=? AND user_id!=?", (uid, pid, uid)
        )
        for kind in ("like", "bookmark"):
            self._correct_recipient(kind, pid, kind, uid)
        refs = self.conn.execute(
            "SELECT * FROM pending_references WHERE target_id=?", (pid,)
        ).fetchall()
        for ref in refs:
            kind, own = ref["kind"], ref["post_id"]
            self.conn.execute(
                "DELETE FROM engagements WHERE source='posts' AND kind=? AND post_id=?",
                (kind + "_unresolved", own),
            )
            if uid == ref["self_id"]:
                self.conn.execute(
                    "DELETE FROM engagements WHERE source='posts' AND kind=? AND post_id=?",
                    (kind, own),
                )
            else:
                self._correct_recipient(kind, own, "posts", uid)
                self.add_engagement(
                    kind, user_id=uid, post_id=own, source="posts", occurred_at=ref["occurred_at"]
                )
        if refs:
            self.conn.execute("DELETE FROM pending_references WHERE target_id=?", (pid,))

    def _correct_recipient(self, kind: str, post_id: str, source: str, uid: str) -> None:
        """Correct a single-author event, merging any duplicates left by older clients."""
        self.conn.execute(
            "UPDATE OR IGNORE engagements SET user_id=? WHERE kind=? AND post_id=? "
            "AND source=? AND user_id IS NOT ?",
            (uid, kind, post_id, source, uid),
        )
        self.conn.execute(
            "DELETE FROM engagements WHERE kind=? AND post_id=? AND source=? AND user_id IS NOT ? "
            "AND EXISTS (SELECT 1 FROM engagements WHERE kind=? AND post_id=? AND source=? "
            "AND user_id=?)",
            (kind, post_id, source, uid, kind, post_id, source, uid),
        )

    def track_reference(
        self, post_id: str, kind: str, target_id: str, self_id: str | None, when: str | None
    ) -> None:
        """Retain the target until an explicit author ID arrives."""
        self.conn.execute(
            "INSERT OR IGNORE INTO pending_references(post_id,kind,target_id,self_id,occurred_at) "
            "SELECT ?,?,?,?,? WHERE NOT EXISTS (SELECT 1 FROM posts_index WHERE post_id=? "
            "AND inferred=0 AND author_id IS NOT NULL)",
            (post_id, kind, target_id, self_id, when, target_id),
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
            "metrics_json, source, ingested_at, on_timeline"
            ") VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(post_id) DO UPDATE SET "
            "user_id = COALESCE(NULLIF(account_posts.user_id, ''), excluded.user_id), "
            "created_at = COALESCE(account_posts.created_at, excluded.created_at), "
            "text = CASE WHEN excluded.text IS NOT NULL AND length(excluded.text) > "
            "COALESCE(length(account_posts.text), 0) "
            "THEN excluded.text ELSE account_posts.text END, "
            "is_repost = MAX(account_posts.is_repost, excluded.is_repost), "
            "is_reply = MAX(account_posts.is_reply, excluded.is_reply), "
            "is_quote = MAX(account_posts.is_quote, excluded.is_quote), "
            "on_timeline = MAX(account_posts.on_timeline, excluded.on_timeline), "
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
                int(source == "account_posts"),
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
        if not existing:
            existing = self.conn.execute(
                "SELECT user_id FROM engagements WHERE engagement_id IN "
                "(SELECT engagement_id FROM engagement_aliases WHERE username = ?) "
                "AND kind = ? AND source = ? AND " + match,
                (handle, kind, source, *params),
            ).fetchone()
        if existing:
            return existing["user_id"]
        account = self.account_by_username(handle)
        return account["user_id"] if account else None

    def resolve_engagements(self) -> None:
        """Compatibility entry point for callers importing profiles directly."""
        self.resolve_pending_identities()

    def resolve_pending_identities(self) -> None:
        """Bind imported facts after a complete profile batch, skipping ambiguous names."""
        rows = self.conn.execute(
            "SELECT * FROM engagements WHERE user_id IS NULL AND username IS NOT NULL"
        ).fetchall()
        pending = self.conn.execute(
            "SELECT decision_id, username FROM decisions "
            "WHERE user_id IS NULL AND username IS NOT NULL"
        ).fetchall()
        saves = self.conn.execute(
            "SELECT save_id, username FROM readwise_saves "
            "WHERE user_id IS NULL AND username IS NOT NULL"
        ).fetchall()
        if not rows and not pending and not saves:
            return
        owners = self.historical_handles()
        for row in rows:
            if uid := owners.get(row["username"].lower()):
                self._bind_engagement(row, uid)
        for row in pending:
            if uid := owners.get(row["username"].lower()):
                self.conn.execute(
                    "UPDATE OR IGNORE decisions SET user_id=? WHERE decision_id=?",
                    (uid, row["decision_id"]),
                )
        for row in saves:
            if uid := owners.get(row["username"].lower()):
                self.conn.execute(
                    "UPDATE readwise_saves SET user_id=?, resolved_by='handle' WHERE save_id=?",
                    (uid, row["save_id"]),
                )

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
        row = self.conn.execute(
            "SELECT engagement_id, username FROM engagements "
            "WHERE user_id=? AND kind=? AND post_id=? AND source=?",
            (uid, kind, post, source),
        ).fetchone()
        if row is None:
            return False
        if not row["username"]:
            self.conn.execute(
                "UPDATE engagements SET username=? WHERE engagement_id=?",
                (username, row["engagement_id"]),
            )
        elif row["username"] != username:
            self.conn.execute(
                "INSERT OR IGNORE INTO engagement_aliases VALUES(?, ?)",
                (row["engagement_id"], username),
            )
        return True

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
            "user_id = CASE WHEN excluded.resolved_by = 'user_id' THEN excluded.user_id "
            "ELSE COALESCE(readwise_saves.user_id, excluded.user_id) END, "
            "resolved_by = CASE WHEN excluded.resolved_by = 'user_id' "
            "OR readwise_saves.user_id IS NULL THEN excluded.resolved_by ELSE resolved_by END, "
            "username = COALESCE(readwise_saves.username, excluded.username), "
            "saved_at = MIN(COALESCE(readwise_saves.saved_at, excluded.saved_at), "
            "COALESCE(excluded.saved_at, readwise_saves.saved_at))",
            (
                source_key,
                origin,
                str(user_id) if user_id else None,
                username.lstrip("@").lower() if username else None,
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
        observed: bool = False,
    ) -> bool:
        if user_id is None and username:
            user_id = self.historical_owner(username)
        username = username.lstrip("@").lower() if username else None
        # A tied correction must sort after the prior label even if the same
        # choice already occurred earlier at this timestamp.
        kinds = LABELS if decision in LABELS else (decision,)
        previous = self.conn.execute(
            "SELECT decision FROM decisions WHERE user_id IS ? AND decided_at IS ? "
            "AND (? IS NOT NULL OR username IS ?) "
            f"AND decision IN ({','.join('?' * len(kinds))}) ORDER BY decision_id DESC LIMIT 1",
            (user_id, decided_at, user_id, username, *kinds),
        ).fetchone()
        if previous and previous["decision"] == decision:
            return False
        cursor = self.conn.execute(
            "INSERT INTO decisions(user_id, username, decision, decided_at, wave, note) "
            "VALUES(?, ?, ?, ?, ?, ?) ON CONFLICT(user_id,username,decision,decided_at) "
            "DO UPDATE SET decision_id=excluded.decision_id, "
            "wave=excluded.wave, note=excluded.note RETURNING decision_id",
            (
                str(user_id) if user_id is not None else None,
                username,
                decision,
                decided_at,
                wave,
                note,
            ),
        )
        decision_id = cursor.fetchone()[0]
        if decision in LABELS:
            capture_decision(self.conn, decision_id, user_id, decided_at, observed=observed)
        return True

    def decisions(self) -> list[dict[str, Any]]:
        return [
            dict(r)
            for r in self.conn.execute(
                "SELECT * FROM decisions ORDER BY COALESCE(decided_at, ''), decision_id"
            )
        ]

    # -- judge / scores ----------------------------------------------------
    def judge_targets(self, run_id: str) -> dict[str, str] | None:
        """An empty export is distinct from a run without any exports."""
        row = self.conn.execute(
            "SELECT targets_json FROM judge_exports WHERE run_id=?", (run_id,)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def record_judge_export(self, run_id: str, targets: dict[str, str]) -> None:
        # A run can be exported in separate batches, e.g. one per bucket.
        combined = (self.judge_targets(run_id) or {}) | targets
        self.conn.execute(
            "INSERT OR REPLACE INTO judge_exports VALUES(?, ?)", (run_id, json.dumps(combined))
        )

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
        from .policy import ASK, LIKELY_CUT, MIN_REVIEW_POSTS

        if not self.has_run(run_id):
            raise ValueError(f"Unknown score run: {run_id}")
        out = []
        for r in self.conn.execute("SELECT * FROM scores WHERE run_id = ?", (run_id,)):
            d = dict(r)
            d["features"] = json.loads(d.pop("features_json") or "{}")
            f = d["features"]
            f.setdefault(
                "needs_posts",
                d["bucket"] in {ASK, LIKELY_CUT}
                and (f.get("cached_post_count") or 0) < MIN_REVIEW_POSTS,
            )
            out.append(d)
        return out

    def latest_run_id(self) -> str | None:
        return self.get_meta("latest_run_id")

    def invalidate_scores(self) -> None:
        self.set_meta("scores_stale", "1")

    def save_run(self, run_id: str, metadata: dict[str, Any]) -> None:
        metadata = {**metadata, "schema_version": SCHEMA_VERSION}
        self.conn.execute(
            "INSERT INTO score_runs(run_id, metadata_json) VALUES(?, ?)",
            (run_id, json.dumps(metadata)),
        )
        self.set_meta("latest_report_id", run_id)
        if not metadata.get("mock"):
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
        return self.queue_by_id(key)

    def queue_by_id(self, key: str) -> dict[str, Any] | None:
        """A resolved queue key must never be interpreted again as a handle."""
        if not valid_user_id(key) and not key.startswith("handle:"):
            raise ValueError("Invalid queue account ID")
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
        if not valid_user_id(user_id) and not user_id.startswith("handle:"):
            raise ValueError("Invalid queue account ID")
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
            + ("WHERE q.status = ? " if selected else "")
            + "ORDER BY q.added_at, q.user_id",
            (selected,) if selected else (),
        )
        return [self._queue_row(r) for r in rows]

    def queue_counts(self) -> dict[str, int]:
        counts = {"pending": 0, "done": 0, "skipped": 0, "removed": 0}
        for r in self.conn.execute("SELECT status, n FROM queue_totals"):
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
        if occurred_at is not None and parse_event_time(occurred_at) is None:
            raise ValueError("Invalid queue event timestamp")
        self.conn.execute(
            "INSERT INTO unfollow_events(event_type, user_id, handle, occurred_at, detail) "
            "VALUES(?, ?, ?, ?, ?)",
            (event_type, user_id, handle, occurred_at or utcnow(), detail),
        )

    def budget_events(self, event_type: str, since: str | None = None) -> Iterable[sqlite3.Row]:
        """Yield unindexed legacy times first, then indexed times newest first.

        The caller can stop at the newest valid indexed cooldown. SQLite accepts
        some invalid calendar dates, so selecting MAX alone can hide a valid row.
        """
        query = (
            f"SELECT occurred_at, detail, {EVENT_TIME_SQL} AS stamp "
            "FROM unfollow_events WHERE event_type = ? AND "
        )
        yield from self.conn.execute(query + f"{EVENT_TIME_SQL} IS NULL", (event_type,))
        condition = "IS NOT NULL" if since is None else ">= julianday(?)"
        yield from self.conn.execute(
            query + f"{EVENT_TIME_SQL} {condition} ORDER BY {EVENT_TIME_SQL} DESC",
            (event_type,) if since is None else (event_type, since),
        )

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
            "decision_evidence",
            "judge_exports",
            "judge_labels",
            "scores",
            "meta",
            "unfollow_queue",
            "unfollow_events",
        ]
        return {
            t: int(self.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in tables
        }
