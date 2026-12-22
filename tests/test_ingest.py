from pathlib import Path

from conftest import CURRENT_IDS

from followscore.ingest import (
    canonical_source_key,
    deduplicated_save_counts,
    ingest_account_posts,
    ingest_activity,
    ingest_decisions,
    ingest_following,
    ingest_posts,
    ingest_reader_docs,
    ingest_readwise_dm_saves,
    ingest_readwise_highlights,
    normalize_name,
    users_index,
)
from followscore.store import Store


def test_users_index_handles_list_and_dict() -> None:
    as_list = [{"id": "1", "username": "alice_systems"}, {"id": 2, "username": "bob_physics"}]
    as_dict = {"1": {"id": "1", "username": "alice_systems"}, "2": "bob_physics"}
    assert set(users_index(as_list)) == {"1", "2"}
    assert set(users_index(as_dict)) == {"1", "2"}
    assert users_index(as_dict)["2"]["username"] == "bob_physics"
    assert users_index(None) == {}


def test_likes_with_list_users_are_recorded(store: Store, raw_dir: Path) -> None:
    stats = ingest_activity(store, raw_dir / "likes.json", "like")
    assert stats["recorded"] == 2
    likes = [e for e in store.engagements() if e["kind"] == "like"]
    assert {e["user_id"] for e in likes} == {"112", "105"}
    assert {e["username"] for e in likes} == {"laura_liked", "erin_quoted"}


def test_bookmarks_with_dict_users_are_recorded(store: Store, raw_dir: Path) -> None:
    stats = ingest_activity(store, raw_dir / "bookmarks.json", "bookmark")
    assert stats["recorded"] == 1
    assert store.engagements()[0]["username"] == "grace_domain"


def test_reingest_is_idempotent(store: Store, raw_dir: Path) -> None:
    ingest_activity(store, raw_dir / "likes.json", "like")
    ingest_activity(store, raw_dir / "likes.json", "like")
    assert len(store.engagements()) == 2


def test_quote_posts_are_captured(store: Store, raw_dir: Path) -> None:
    ingest_following(store, raw_dir / "following_old.jsonl", taken_at="2026-11-15T00:00:00Z")
    ingest_activity(store, raw_dir / "likes.json", "like")  # indexes post 5002 -> erin
    stats = ingest_posts(store, raw_dir / "posts.json")
    quotes = [e for e in store.engagements() if e["kind"] == "quote"]
    # 8001 resolved via post index (5002 liked), 8002 via expanded URL
    assert stats["quote"] == 2
    assert {e["user_id"] for e in quotes} == {"105", "102"}
    assert stats["repost"] == 1 and stats["reply"] == 1 and stats["original"] == 1
    kinds = {(e["kind"], e["user_id"]) for e in store.engagements()}
    assert ("repost", "101") in kinds
    assert ("reply", "110") in kinds


def test_quote_via_includes(store: Store, tmp_path: Path) -> None:
    from conftest import write_json

    p = write_json(
        tmp_path / "posts_inc.json",
        {
            "posts": [
                {
                    "id": "1",
                    "author_id": "900000",
                    "created_at": "2026-12-01T00:00:00Z",
                    "text": "q",
                    "referenced_tweets": [{"type": "quoted", "id": "55"}],
                }
            ],
            "includes": {
                "tweets": [{"id": "55", "author_id": "112"}],
                "users": [{"id": "112", "username": "laura_liked"}],
            },
        },
    )
    stats = ingest_posts(store, p)
    assert stats["quote"] == 1
    assert store.engagements()[0]["user_id"] == "112"


def test_unresolved_quote_is_tracked_not_misattributed(store: Store, tmp_path: Path) -> None:
    from conftest import write_json

    p = write_json(
        tmp_path / "posts_u.json",
        {
            "posts": [
                {
                    "id": "1",
                    "author_id": "900000",
                    "text": "hmm",
                    "referenced_tweets": [{"type": "quoted", "id": "424242"}],
                }
            ]
        },
    )
    stats = ingest_posts(store, p)
    assert stats["quote_unresolved"] == 1
    assert [e["kind"] for e in store.engagements()] == ["quote_unresolved"]


def test_snapshots_and_negative_bios_preserved(store: Store, raw_dir: Path) -> None:
    ingest_following(store, raw_dir / "following_old.jsonl", taken_at="2026-11-15T00:00:00Z")
    ingest_following(store, raw_dir / "following_current.jsonl", taken_at="2026-12-10T00:00:00Z")
    assert store.current_following_ids() == set(CURRENT_IDS)
    # carol was unfollowed but her bio from the November snapshot is kept
    carol = store.historical_profile("103")
    assert "Airdrop" in carol["description"]
    assert "103" in store.ever_followed_ids()


def test_negative_training_rows_have_bios(store: Store, raw_dir: Path, dated_posts) -> None:
    from followscore.config import load_config
    from followscore.features import training_rows

    ingest_following(store, raw_dir / "following_old.jsonl", taken_at="2026-11-15T00:00:00Z")
    ingest_following(store, raw_dir / "following_current.jsonl", taken_at="2026-12-10T00:00:00Z")
    ingest_account_posts(store, dated_posts)
    ingest_decisions(store, raw_dir / "decisions.csv")
    rows, labels, weights, info = training_rows(store, load_config())
    assert info["positives"] == 2 and info["negatives"] == 3
    assert info["negatives_missing_bio"] == 0
    for f, y in zip(rows, labels, strict=True):
        if y == 0:
            assert f.description.strip(), f.username


def test_canonical_source_key_normalizes_hosts() -> None:
    a = canonical_source_key("https://x.com/ken_saved/status/9001")
    b = canonical_source_key("https://twitter.com/ken_saved/status/9001?s=20")
    c = canonical_source_key(post_id="9001")
    assert a == b == c == "x:9001"
    assert (
        canonical_source_key("https://www.graceblog.example/post-1/")
        == "url:graceblog.example/post-1"
    )
    assert normalize_name("Gràce  Hopper-Fan 🚀") == "grace hopper fan"


def test_readwise_dedup_and_entity_resolution(store: Store, raw_dir: Path) -> None:
    ingest_following(store, raw_dir / "following_old.jsonl", taken_at="2026-11-15T00:00:00Z")
    ingest_readwise_highlights(store, raw_dir / "highlights.json")
    ingest_reader_docs(store, raw_dir / "reader_docs.json")
    ingest_readwise_dm_saves(store, raw_dir / "dm_saves.json")
    counts = deduplicated_save_counts(store)
    # ken: post 9001 appears as two highlights + a Reader doc + a DM save -> ONE save
    assert counts["111"]["saves"] == 1
    assert set(counts["111"]["origins"]) == {"highlight", "reader", "dm"}
    # grace resolved by display name / profile domain rather than handle
    assert counts["107"]["saves"] == 1
    rows = [r for r in store.readwise_saves() if r["user_id"] == "107"]
    assert rows[0]["resolved_by"] in {"name", "domain"}
    assert counts["105"]["saves"] == 1


def test_domain_resolution_requires_unique_domain(store: Store) -> None:
    from followscore.ingest import EntityResolver

    store.upsert_account({"user_id": "1", "username": "a_one", "url": "https://shared.example"})
    store.upsert_account({"user_id": "2", "username": "b_two", "url": "https://shared.example/x"})
    store.upsert_account({"user_id": "3", "username": "c_three", "url": "https://unique.example"})
    r = EntityResolver(store)
    assert r.resolve(urls=["https://shared.example/post"])[0] is None
    assert r.resolve(urls=["https://unique.example/post"]) == ("3", None, "domain")


def test_decision_status_mapping(store: Store, raw_dir: Path) -> None:
    stats = ingest_decisions(store, raw_dir / "decisions.csv")
    assert stats == {"keep": 2, "cut": 3}
    assert {d["decision"] for d in store.decisions()} == {"keep", "cut"}
