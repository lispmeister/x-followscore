"""Interrupt upgrades on isolated, synthetic stores and verify retry safety."""

import sqlite3
import subprocess
import sys
from contextlib import closing

import pytest

from followscore.store import SCHEMA_VERSION, Store


def legacy_store(path, version):
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE engagements (
                engagement_id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT,
                username TEXT, kind TEXT NOT NULL, post_id TEXT, occurred_at TEXT, source TEXT,
                UNIQUE (kind, post_id, source)
            );
            INSERT INTO engagements VALUES(17,'83001','synthetic_one','dm','44',NULL,'dm');
        """)
        conn.execute("INSERT INTO meta VALUES('schema_version', ?)", (str(version),))


def snapshot(path):
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        return list(conn.iterdump())


@pytest.mark.parametrize("crash", [False, True], ids=["exception", "abrupt-exit"])
def test_failed_upgrade_restores_schema_and_data_then_retries(tmp_path, monkeypatch, crash):
    path = tmp_path / "before.db"
    legacy_store(path, 3)
    original = snapshot(path)
    if crash:
        # Simulate termination after the table rebuild, with no Python rollback/close.
        code = """
import os, sys
from followscore.store import Store
def interrupt(self, key, value):
    assert key == "schema_version"
    os._exit(73)
Store.set_meta = interrupt
Store(sys.argv[1])
"""
        result = subprocess.run([sys.executable, "-c", code, str(path)], timeout=15)
        assert result.returncode == 73
    else:

        def interrupt(self, key, value):
            assert key == "schema_version"
            raise sqlite3.OperationalError("simulated write failure")

        with monkeypatch.context() as m:
            m.setattr(Store, "set_meta", interrupt)
            with pytest.raises(sqlite3.OperationalError, match="simulated write failure"):
                Store(path)
    assert snapshot(path) == original
    with Store(path) as s:
        assert s.get_meta("schema_version") == str(SCHEMA_VERSION)
        assert s.engagements()[0]["engagement_id"] == 17
        assert s.add_engagement("dm", user_id="83002", post_id="44", source="dm")
        assert not s.add_engagement("dm", user_id="83001", post_id="44", source="dm")
    with Store(path) as s:
        assert len(s.engagements()) == 2
        assert s.conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_newer_schema_is_left_untouched(tmp_path):
    path = tmp_path / "newer.db"
    legacy_store(path, SCHEMA_VERSION + 1)
    original = snapshot(path)
    with pytest.raises(ValueError, match="newer"):
        Store(path)
    assert snapshot(path) == original


def test_schema_version_is_rechecked_after_acquiring_write_lock(tmp_path, monkeypatch):
    path = tmp_path / "concurrent.db"
    legacy_store(path, 3)
    migrate = Store._migrate

    def competing_upgrade(self):
        # A newer client commits after our initial read but before our write transaction.
        with closing(sqlite3.connect(path)) as other, other:
            other.execute(
                "UPDATE meta SET value = ? WHERE key = 'schema_version'", (str(SCHEMA_VERSION + 1),)
            )
        migrate(self)

    monkeypatch.setattr(Store, "_migrate", competing_upgrade)
    with pytest.raises(ValueError, match="newer"):
        Store(path)
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT value FROM meta").fetchone()[0] == str(SCHEMA_VERSION + 1)
        assert not conn.execute("PRAGMA table_info(queue_reservations)").fetchall()


def test_v4_repair_preserves_distinct_recipients_and_reservations(tmp_path):
    path = tmp_path / "v4.db"
    with Store(path) as s:
        s.upsert_account({"id": "83001", "username": "synthetic_one"})
        s.save_run("old-run", {})
        s.conn.executescript("""
            DROP TABLE queue_reservations;
            DROP TABLE unfollow_queue;
            CREATE TABLE unfollow_queue (
                user_id TEXT PRIMARY KEY, handle TEXT, status TEXT NOT NULL DEFAULT 'pending',
                added_at TEXT NOT NULL, updated_at TEXT NOT NULL, note TEXT, approved_by TEXT
            );
            CREATE TABLE queue_reservations (
                user_id TEXT PRIMARY KEY REFERENCES unfollow_queue(user_id),
                expires_at TEXT NOT NULL
            );
            INSERT INTO unfollow_queue(user_id, handle, added_at, updated_at)
                VALUES ('83001','synthetic_one','2026-01-01','2026-01-01');
            INSERT INTO queue_reservations VALUES ('83001','2026-01-01T00:15:00+00:00');
            INSERT INTO engagements VALUES
                (11,NULL,'synthetic_one','dm','44',NULL,'dm'),
                (12,'83001',NULL,'dm','44',NULL,'dm'),
                (13,'83002',NULL,'dm','44',NULL,'dm'),
                (14,NULL,'synthetic_one','dm','dm:synthetic_one:2026-01-01','2026-01-01','dm'),
                (15,'83001',NULL,'dm','dm:83001:2026-01-01','2026-01-01','dm'),
                (16,NULL,'synthetic_one','mention','45',NULL,'posts');
            UPDATE meta SET value = '4' WHERE key = 'schema_version';
        """)
    with Store(path) as s:
        assert {e["engagement_id"]: e["user_id"] for e in s.engagements()} == {
            12: "83001",
            13: "83002",
            15: "83001",
            16: "83001",
        }
        assert s.get_meta("scores_stale") == "1"
        assert s.active_reservations("2026-01-01T00:01:00+00:00") == {
            "83001": "2026-01-01T00:15:00+00:00"
        }
        batch = s.reservation_id("83001")
        assert batch and s.queue_find("83001")["reservation_count"] == 1
    before = snapshot(path)
    with Store(path) as s:
        assert s.reservation_id("83001") == batch
    assert snapshot(path) == before
