"""Synthetic fixtures only. Every handle, id and URL here is invented."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from followscore.store import Store


@pytest.fixture(autouse=True)
def isolate_private_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("FOLLOWSCORE_DATA_DIR", str(tmp_path / "test-data"))
    monkeypatch.delenv("FOLLOWSCORE_CONFIG_DIR", raising=False)


SELF_ID = "900000"


def user(
    uid: str,
    username: str,
    name: str,
    description: str,
    followers: int = 1000,
    url: str | None = None,
    last_post: str | None = "2026-12-01T00:00:00.000Z",
    created: str = "2018-01-01T00:00:00.000Z",
    posts: int = 500,
) -> dict[str, Any]:
    u: dict[str, Any] = {
        "id": uid,
        "username": username,
        "name": name,
        "description": description,
        "url": url or "",
        "created_at": created,
        "public_metrics": {
            "followers_count": followers,
            "following_count": 300,
            "post_count": posts,
            "listed_count": 5,
        },
    }
    if last_post:
        u["most_recent_post"] = {"id": f"7{uid}", "created_at": last_post, "text": "hello"}
    return u


# Historical snapshot (November): everyone is followed, bios present.
OLD_FOLLOWING = [
    user(
        "101",
        "alice_systems",
        "Alice Systems",
        "Systems engineer. Open source compilers and Linux.",
    ),
    user("102", "bob_physics", "Bob Physics", "Physicist working on fusion reactors and plasma."),
    user("103", "carol_promo", "Carol", "Crypto signals group. Airdrop hunter. 100x presale."),
    user("104", "dave_builder", "Dave", "Building rockets."),
    user("105", "erin_quoted", "Erin Q", "AI research, language models."),
    user("106", "frank_cryptic", "Frank", "", followers=400),
    user("107", "grace_domain", "Grace Hopper Fan", "Writer.", url="https://graceblog.example"),
    user("108", "heidi_brand", "Heidi Co", "Official account. We build tools. Customer support."),
    user("109", "ivan_dormant", "Ivan", "Just here.", last_post="2024-01-01T00:00:00.000Z"),
    user("110", "judy_workspace", "Judy", "Designing my workspace and workflow tools."),
    user("111", "ken_saved", "Ken Saved", "Notes on things.", followers=900000),
    user("112", "laura_liked", "Laura", "Aerospace engineer. Spaceflight and satellites."),
]

# Current snapshot (December): carol, dave and ken were unfollowed.
CURRENT_IDS = ["101", "102", "105", "106", "107", "108", "109", "110", "112"]
CURRENT_FOLLOWING = [u for u in OLD_FOLLOWING if u["id"] in CURRENT_IDS]

DECISIONS_CSV = """date,handle,user_id,status
2026-11-20,alice_systems,101,kept
2026-11-20,bob_physics,102,kept
2026-11-25,carol_promo,103,unfollowed
2026-11-25,dave_builder,104,unfollowed
2026-12-01,ken_saved,111,unfollowed
"""


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def write_json(path: Path, obj: Any) -> Path:
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


@pytest.fixture
def dated_posts(tmp_path: Path) -> Path:
    return write_json(
        tmp_path / "training_posts.json",
        [
            {
                "id": f"8{uid}{i}",
                "author_id": uid,
                "text": f"Fixture text {i}",
                "created_at": "2026-11-17",
            }
            for uid in ("101", "102", "103", "104", "111")
            for i in range(3)
        ],
    )


@pytest.fixture
def store() -> Store:
    s = Store(":memory:")
    yield s
    s.close()


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    d = tmp_path / "raw"
    d.mkdir()
    write_jsonl(d / "following_old.jsonl", OLD_FOLLOWING)
    write_jsonl(d / "following_current.jsonl", CURRENT_FOLLOWING)
    (d / "decisions.csv").write_text(DECISIONS_CSV, encoding="utf-8")
    # likes: users as a LIST (the shape the old code dropped)
    write_json(
        d / "likes.json",
        {
            "count": 2,
            "users": [
                {"id": "112", "username": "laura_liked", "name": "Laura", "description": ""},
                {"id": "105", "username": "erin_quoted", "name": "Erin Q", "description": ""},
            ],
            "posts": [
                {"id": "5001", "author_id": "112", "created_at": "2026-12-02T10:00:00.000Z"},
                {"id": "5002", "author_id": "105", "created_at": "2026-12-03T10:00:00.000Z"},
            ],
        },
    )
    # bookmarks: users as a DICT keyed by id
    write_json(
        d / "bookmarks.json",
        {
            "count": 1,
            "users": {"107": {"id": "107", "username": "grace_domain", "name": "Grace"}},
            "posts": [{"id": "6001", "author_id": "107", "created_at": "2026-12-04T10:00:00Z"}],
        },
    )
    write_json(
        d / "posts.json",
        {
            "posts": [
                {
                    "id": "8001",
                    "author_id": SELF_ID,
                    "created_at": "2026-12-05T10:00:00.000Z",
                    "text": "great thread",
                    "referenced_tweets": [{"type": "quoted", "id": "5002"}],
                },
                {
                    "id": "8002",
                    "author_id": SELF_ID,
                    "created_at": "2026-12-06T10:00:00.000Z",
                    "text": "agree",
                    "referenced_tweets": [{"type": "quoted", "id": "7777"}],
                    "entities": {
                        "urls": [
                            {
                                "url": "https://t.example/abc",
                                "expanded_url": "https://x.com/bob_physics/status/7777",
                            }
                        ]
                    },
                },
                {
                    "id": "8003",
                    "author_id": SELF_ID,
                    "created_at": "2026-12-06T11:00:00.000Z",
                    "text": "RT @alice_systems: compilers",
                    "referenced_tweets": [{"type": "retweeted", "id": "7101"}],
                },
                {
                    "id": "8004",
                    "author_id": SELF_ID,
                    "created_at": "2026-12-07T11:00:00.000Z",
                    "text": "@judy_workspace nice",
                    "in_reply_to_user_id": "110",
                    "referenced_tweets": [{"type": "replied_to", "id": "7110"}],
                },
                {
                    "id": "8005",
                    "author_id": SELF_ID,
                    "created_at": "2026-12-08T11:00:00.000Z",
                    "text": "original thought",
                },
            ]
        },
    )
    # Readwise highlights: book_meta keyed by book id. Post 9001 saved twice (two highlights).
    write_json(
        d / "highlights.json",
        {
            "book_meta": {
                "301": {
                    "title": "Ken Saved on X",
                    "author": "Ken Saved",
                    "source_url": "https://x.com/ken_saved/status/9001",
                },
                "302": {
                    "title": "Grace Hopper Fan",
                    "author": "Grace Hopper Fan",
                    "source_url": "https://graceblog.example/post-1",
                },
            },
            "highlights": [
                {
                    "id": 1,
                    "book_id": 301,
                    "text": "a",
                    "highlighted_at": "2026-03-01T00:00:00Z",
                },
                {
                    "id": 2,
                    "book_id": 301,
                    "text": "b",
                    "highlighted_at": "2026-03-01T00:00:00Z",
                },
                {
                    "id": 3,
                    "book_id": 302,
                    "text": "c",
                    "highlighted_at": "2026-04-01T00:00:00Z",
                },
            ],
        },
    )
    write_json(
        d / "reader_docs.json",
        {
            "docs": [
                {
                    "id": "d1",
                    "url": "https://x.com/i/article/1",
                    "source_url": "https://twitter.com/ken_saved/status/9001",
                    "author": "Ken Saved",
                    "saved_at": "2026-03-02T00:00:00Z",
                },
                {
                    "id": "d2",
                    "source_url": "https://x.com/erin_quoted/status/9002",
                    "author": "Erin Q",
                    "saved_at": "2026-05-02T00:00:00Z",
                },
            ]
        },
    )
    write_json(
        d / "dm_saves.json",
        [
            {"ts": "2026-03-03T00:00:00Z", "handle": "ken_saved", "post_id": "9001"},
            {"ts": "2026-06-03T00:00:00Z", "handle": None, "post_id": "9003"},
        ],
    )
    return d
