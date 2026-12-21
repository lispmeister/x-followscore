"""Cross-file identity repairs and label integrity with invented accounts."""

import io
import json
from itertools import permutations

import pytest
from conftest import write_json

from followscore.cli import main
from followscore.config import load_config
from followscore.features import build_features, latest_decisions
from followscore.ingest import (
    ingest_account_posts,
    ingest_activity,
    ingest_decisions,
    ingest_dms,
    ingest_following,
    ingest_handle_list,
    ingest_posts,
    ingest_readwise_dm_saves,
)
from followscore.store import Store

A, B = "82021", "82022"
H, NEW = "fixture_owner", "fixture_alias"
FIRST = [{"id": A, "username": H, "protected": True}]
SECOND = [
    {"id": A, "username": NEW, "protected": True},
    {"id": B, "username": H, "protected": True},
]


def snapshot(store, root, changed=False):
    ingest_following(
        store,
        write_json(root / "profiles.json", SECOND if changed else FIRST),
        "2026-04-01" if changed else "2026-03-01",
    )


def test_decisions_bind_once_after_profile_import(store, tmp_path):
    for kind in ("known_identity", "keep"):
        store.add_decision(kind, user_id=None, username=H)
    snapshot(store, tmp_path)
    snapshot(store, tmp_path, True)
    decisions = latest_decisions(store)
    assert set(decisions) == {A}
    assert decisions[A]["known_identity"] and decisions[A]["decision"] == "keep"
    assert {d["user_id"] for d in store.decisions()} == {A}


@pytest.mark.parametrize("ambiguous", [True, False])
def test_upgrade_only_binds_unambiguous_decisions(tmp_path, ambiguous):
    path = tmp_path / "legacy.db"
    with Store(path) as s:
        snapshot(s, tmp_path)
        if ambiguous:
            snapshot(s, tmp_path, True)
        s.conn.execute("INSERT INTO decisions(username,decision) VALUES(?, 'known_identity')", (H,))
        s.set_meta("schema_version", 5)
    with Store(path) as s:
        assert s.decisions()[0]["user_id"] == (None if ambiguous else A)
        assert set(latest_decisions(s)) == (set() if ambiguous else {A})


def test_reused_handle_does_not_bind_archived_decisions_to_new_owner(store, tmp_path):
    snapshot(store, tmp_path)
    snapshot(store, tmp_path, True)
    path = write_json(tmp_path / "list.json", [H])
    assert ingest_handle_list(store, path, "known_identity")["unresolved"] == 1
    ingest_decisions(store, write_json(path, [{"decision": "keep", "handle": H}]))
    assert not latest_decisions(store)
    assert all(row["user_id"] is None for row in store.decisions())


def test_readwise_binds_pending_saves_once(store, tmp_path):
    path = write_json(tmp_path / "saves.json", [{"post_id": "41001", "handle": H}])
    ingest_readwise_dm_saves(store, path)
    snapshot(store, tmp_path)
    snapshot(store, tmp_path, True)
    ingest_readwise_dm_saves(store, path)
    assert [row["user_id"] for row in store.readwise_saves()] == [A]


def test_readwise_replay_prefers_explicit_id(store, tmp_path):
    rows = [{"handle": H, "user_id": A, "post_id": str(41000 + i)} for i in range(5)]
    path = write_json(tmp_path / "saves.json", rows)
    snapshot(store, tmp_path)
    ingest_readwise_dm_saves(store, path)
    snapshot(store, tmp_path, True)
    ingest_readwise_dm_saves(store, path)
    ingest_readwise_dm_saves(
        store,
        write_json(path, [{"handle": H, "post_id": "41000"}, {"handle": H, "post_id": "42000"}]),
    )
    feats = build_features(store, load_config(tmp_path))
    assert feats[A].readwise_saves == 5 and feats[A].affinity == "A2"
    assert feats[B].readwise_saves == 0


@pytest.mark.parametrize("kind", ["like", "bookmark"])
@pytest.mark.parametrize("timeline_first", [True, False])
def test_explicit_post_author_repairs_url_guess(store, tmp_path, kind, timeline_first):
    snapshot(store, tmp_path)
    snapshot(store, tmp_path, True)
    timeline = write_json(tmp_path / "post.json", [{"id": "51", "author_id": A, "text": "fixture"}])
    likes = write_json(
        tmp_path / "activity.json",
        [{"id": "51", "url": f"https://x.com/{H}/status/51", "text": "fixture"}],
    )
    if timeline_first:
        ingest_account_posts(store, timeline)
    ingest_activity(store, likes, kind)
    ingest_account_posts(store, timeline)
    ingest_activity(store, likes, kind)
    assert store.post_author("51")[0] == A
    assert [r["user_id"] for r in store.account_posts()] == [A]
    assert [r["user_id"] for r in store.engagements()] == [A]


@pytest.mark.parametrize("pid", [None, "52"])
@pytest.mark.parametrize("order", [False, True])
def test_dm_preserves_two_aliases_after_merge(store, tmp_path, pid, order):
    message = {"post_id": pid, "ts": "2026-03-02"}
    old = write_json(tmp_path / "old.json", [{**message, "handle": H}])
    new = write_json(tmp_path / "new.json", [{**message, "handle": NEW, "user_id": A}])
    for path in [new, old] if order else [old, new]:
        ingest_dms(store, path)
    snapshot(store, tmp_path)
    snapshot(store, tmp_path, True)
    assert ingest_dms(store, old) == 0
    assert [r["user_id"] for r in store.engagements()] == [A]


def test_sparse_profiles_are_order_independent(tmp_path):
    rows = [
        {"id": A, "username": H, "protected": False, "description": "old"},
        {"id": A, "username": NEW, "protected": True, "description": "latest"},
        {"id": A},
    ]
    for order in permutations(range(3)):
        with Store(":memory:") as s:
            for i in order:
                ingest_following(
                    s, write_json(tmp_path / "users.json", [rows[i]]), f"2026-01-0{i + 1}"
                )
            a = s.get_account(A)
            assert (a["username"], a["protected"], a["description"]) == (NEW, 1, "latest"), order


@pytest.mark.parametrize(
    ("ref", "kind"), [("quoted", "quote"), ("replied_to", "reply"), ("retweeted", "repost")]
)
@pytest.mark.parametrize("with_handle", [True, False])
def test_late_reference_resolution_across_sessions(tmp_path, ref, kind, with_handle):
    path = tmp_path / "late.db"
    post = {"id": "81", "referenced_tweets": [{"id": "82", "type": ref}]}
    if with_handle:
        post["entities"] = {"urls": [{"url": f"https://x.com/{H}/status/82"}]}
    own = write_json(tmp_path / "own.json", [post])
    timeline = write_json(
        tmp_path / "other.json", [{"id": "82", "author_id": A, "text": "fixture"}]
    )
    with Store(path) as s:
        ingest_posts(s, own)
        if with_handle:
            assert s.engagements()[0]["username"] == H
    with Store(path) as s:
        snapshot(s, tmp_path)
        if with_handle:
            assert s.engagements()[0]["user_id"] == A
        ingest_account_posts(s, timeline)
        ingest_account_posts(s, timeline)
        ingest_posts(s, own)
        assert [(r["kind"], r["user_id"]) for r in s.engagements()] == [(kind, A)]
        assert build_features(s, load_config(tmp_path))[A].affinity == "A2"


def test_blank_first_csv_column_and_tied_decision_corrections(store, tmp_path):
    snapshot(store, tmp_path)
    csv = tmp_path / "input.csv"
    csv.write_text(f"handle,user_id\n,{A}\n")
    assert ingest_handle_list(store, csv, "known_identity")["resolved"] == 1
    csv.write_text(
        "date,handle,user_id,status\n"
        + "".join(f"2026-04-06,{H},{A},{v}\n" for v in ("keep", "cut", "keep"))
    )
    assert ingest_decisions(store, csv) == {"keep": 1}
    assert ingest_decisions(store, csv) == {"unchanged": 1}
    assert latest_decisions(store)[A]["decision"] == "keep"
    assert len(store.decisions()) == 2


def test_tied_corrections_across_imports_are_idempotent(store):
    fields = {"user_id": A, "username": H, "decided_at": "2026-03-01"}
    for label in ("keep", "cut", "keep"):
        assert store.add_decision(label, **fields)
        assert latest_decisions(store)[A]["decision"] == label
    assert not store.add_decision("keep", **fields)
    assert len(store.decisions()) == 2


def test_suggestions_do_not_displace_training_labels(tmp_path, monkeypatch):
    argv = ["--data-dir", str(tmp_path), "decide"]
    assert main([*argv, "--keep", A]) == 0
    data = [{"user_id": A, "decision": "suggested"}]
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(data)))
    assert main([*argv, "--json-stdin"]) == 2
    with Store(tmp_path / "followscore.db") as s:
        assert len(s.decisions()) == 1
        s.add_decision("suggested", user_id=A, decided_at="2099-01-01")
        assert latest_decisions(s)[A]["decision"] == "keep"
