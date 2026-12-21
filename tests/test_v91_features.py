"""Tests for v9.1 features: post-first scoring, dry-run bug fixes, and agentic CLI."""

from __future__ import annotations

import io
import json
from pathlib import Path

from followscore.cli import main
from followscore.config import load_config
from followscore.ingest import (
    ingest_account_posts,
    ingest_activity,
    ingest_following,
    ingest_posts,
    read_json,
)
from followscore.store import Store


def test_read_json_handles_unicode_line_separators(tmp_path: Path) -> None:
    """Regression test: U+2028 / U+2029 inside bio strings must not split JSONL lines."""
    p = tmp_path / "following_2026-12-15.jsonl"
    row1 = {
        "id": "301",
        "username": "u_sep",
        "name": "Sep",
        "description": "Line1\u2028Line2\u2029End",
    }
    row2 = {"id": "302", "username": "u_ok", "name": "Ok", "description": "Normal bio"}
    # Write literal U+2028 / U+2029 (ensure_ascii=False)
    p.write_text(
        json.dumps(row1, ensure_ascii=False) + "\n" + json.dumps(row2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    rows = read_json(p)
    assert len(rows) == 2
    assert rows[0]["id"] == "301"
    assert "\u2028" in rows[0]["description"]

    with Store(":memory:") as store:
        sid = ingest_following(store, p)
        assert sid == 1
        snap = store.latest_snapshot()
        assert snap is not None and snap["taken_at"].startswith("2026-12-15")
        assert store.get_account("301")["username"] == "u_sep"


def test_native_export_shapes_and_auto_post_capture(store: Store, tmp_path: Path) -> None:
    """Native likes/bookmarks/refPosts keys and automatic account_posts capture."""
    likes_path = tmp_path / "x_likes.json"
    likes_path.write_text(
        json.dumps(
            {
                "likes": [
                    {
                        "id": "9101",
                        "author_id": "401",
                        "created_at": "2026-12-01T00:00:00Z",
                        "text": "Open source compiler optimizations for RISC-V.",
                    }
                ],
                "users": [{"id": "401", "username": "comp_dev", "name": "Comp Dev"}],
            }
        ),
        encoding="utf-8",
    )
    bm_path = tmp_path / "x_bookmarks.json"
    bm_path.write_text(
        json.dumps(
            {
                "bookmarks": [
                    {
                        "id": "9102",
                        "author_id": "402",
                        "created_at": "2026-12-02T00:00:00Z",
                        "text": "Fission reactor thermal efficiency notes.",
                    }
                ],
                "users": {"402": {"id": "402", "username": "nuc_dev", "name": "Nuc Dev"}},
            }
        ),
        encoding="utf-8",
    )
    posts_path = tmp_path / "x_posts.json"
    posts_path.write_text(
        json.dumps(
            {
                "posts": [
                    {
                        "id": "9201",
                        "author_id": "999999",
                        "created_at": "2026-12-03T00:00:00Z",
                        "text": "Great point",
                        "referenced_tweets": [{"type": "quoted", "id": "9103"}],
                    }
                ],
                "refPosts": {
                    "9103": {
                        "author_id": "403",
                        "created_at": "2026-12-03T00:00:00Z",
                        "text": "Orbital mechanics of reusable launch vehicles.",
                    }
                },
                "users": [{"id": "403", "username": "orb_dev", "name": "Orb Dev"}],
            }
        ),
        encoding="utf-8",
    )

    s_like = ingest_activity(store, likes_path, "like")
    s_bm = ingest_activity(store, bm_path, "bookmark")
    s_posts = ingest_posts(store, posts_path, self_id="999999")
    assert s_like["posts_captured"] == 1
    assert s_bm["posts_captured"] == 1
    assert s_posts["quote"] == 1
    assert s_posts["posts_captured"] == 1
    assert len(store.account_posts("401")) == 1
    assert len(store.account_posts("402")) == 1
    assert len(store.account_posts("403")) == 1


def test_ingest_account_posts_all_shapes(store: Store, tmp_path: Path) -> None:
    store.upsert_account(
        {"user_id": "501", "username": "alpha_user"}, observed_at="2026-12-01T00:00:00Z"
    )
    store.commit()

    # Shape 1: raw X API v2 {"data": [...], "includes": {"users": [...]}}
    v2_path = tmp_path / "v2.json"
    v2_path.write_text(
        json.dumps(
            {
                "data": [
                    {
                        "id": "p1",
                        "author_id": "501",
                        "created_at": "2026-12-01T00:00:00Z",
                        "text": "post 1",
                    }
                ],
                "includes": {"users": [{"id": "501", "username": "alpha_user"}]},
            }
        ),
        encoding="utf-8",
    )
    # Shape 2: {handle_or_user_id: [posts...]} map
    map_path = tmp_path / "map.json"
    map_path.write_text(
        json.dumps(
            {
                "@alpha_user": [
                    {"id": "p2", "created_at": "2026-12-02T00:00:00Z", "text": "post 2"},
                    {
                        "id": "p3",
                        "created_at": "2026-12-03T00:00:00Z",
                        "text": "RT @someone: repost",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    r1 = ingest_account_posts(store, v2_path)
    r2 = ingest_account_posts(store, map_path)
    assert r1["stored"] == 1
    assert r2["stored"] == 2
    posts = store.account_posts("501")
    assert len(posts) == 3
    assert posts[0]["is_repost"] is True


def test_single_env_var_config_autodiscovery(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("FOLLOWSCORE_CONFIG_DIR", raising=False)
    monkeypatch.setenv("FOLLOWSCORE_DATA_DIR", str(tmp_path))
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "policy.yaml").write_text("target_following: 777\n", encoding="utf-8")

    cfg = load_config()
    assert cfg.resolved_config_dir == cfg_dir
    assert cfg.policy_get("target_following") == 777


def test_cold_start_doctor_needs_posts_judge_decide_and_next_batch(
    raw_dir: Path, tmp_path: Path, capsys, monkeypatch
) -> None:
    data = tmp_path / "priv"
    base = ["--data-dir", str(data)]

    assert main([*base, "init", "--json"]) == 0
    capsys.readouterr()

    # Ingest ONLY following snapshot (zero decisions -> cold-start mode)
    assert (
        main(
            [
                *base,
                "ingest",
                "--following",
                str(raw_dir / "following_current.jsonl"),
                "--snapshot-at",
                "2026-12-10T00:00:00Z",
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()

    # Doctor reports cold-start and auto-discovered config
    assert main([*base, "doctor", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["cold_start"] is True
    assert doc["config"]["using_example_config"] is False
    assert doc["following"]["count"] == 9

    # Cold-start score works cleanly without model.json
    assert main([*base, "score", "--run-id", "cold-1", "--json"]) == 0
    sc = json.loads(capsys.readouterr().out)
    assert sc["cold_start"] is True
    assert sc["scored"] == 9

    # Report renders cold-start banner
    out_dir = tmp_path / "rep"
    assert main([*base, "report", "--out", str(out_dir), "--json"]) == 0
    capsys.readouterr()
    assert "cold-start" in (out_dir / "cold-1.md").read_text(encoding="utf-8").lower()

    # needs-posts flags Ask/Likely cut accounts with < 3 cached posts
    assert main([*base, "needs-posts", "--min-posts", "3", "--limit", "10", "--json"]) == 0
    np_out = json.loads(capsys.readouterr().out)
    assert np_out["total_flagged"] >= 1
    assert all(a["cached_posts"] < 3 for a in np_out["accounts"])

    # Complete the post-first loop before judging the account.
    posts_path = tmp_path / "more.json"
    posts_path.write_text(
        json.dumps(
            [{"id": f"540{i}", "author_id": "106", "text": f"fixture note {i}"} for i in range(3)]
        )
    )
    assert main([*base, "ingest", "--account-posts", str(posts_path)]) == 0
    assert main([*base, "score", "--run-id", "with-posts"]) == 0
    capsys.readouterr()

    # judge-export produces JSON with recent_posts field
    assert (
        main(
            [
                *base,
                "judge-export",
                "--bucket",
                "Ask,Likely cut",
                "--limit",
                "5",
                "--format",
                "json",
            ]
        )
        == 0
    )
    je = json.loads(capsys.readouterr().out)
    assert len(je["accounts"]) >= 1
    assert "recent_posts" in je["accounts"][0]

    # judge-import via stdin persists labels and affects re-score
    judge_payload = json.dumps(
        {
            "results": [
                {
                    "user_id": je["accounts"][0]["user_id"],
                    "evidence_id": je["accounts"][0]["evidence_id"],
                    "topic_pillars": ["ai_ml"],
                    "archetype": "builder_researcher",
                    "affinity": "A0",
                    "feed_cost": "low",
                    "suggested_bucket": "Likely keep",
                    "confidence": 0.9,
                    "reason": "Posts strong AI research",
                }
            ]
        }
    )
    monkeypatch.setattr("sys.stdin", io.StringIO(judge_payload))
    assert main([*base, "judge-import", "-", "--json"]) == 0
    ji = json.loads(capsys.readouterr().out)
    assert ji["imported"] == 1

    assert main([*base, "score", "--run-id", "cold-2", "--json"]) == 0
    sc2 = json.loads(capsys.readouterr().out)
    assert sc2["judge_labels_used"] >= 1

    # next-batch returns clean JSON
    assert main([*base, "next-batch", "--limit", "5", "--json"]) == 0
    nb = json.loads(capsys.readouterr().out)
    assert nb["returned"] >= 1

    # decide logs conversational approvals directly
    assert (
        main(
            [
                *base,
                "decide",
                "--keep",
                "@alice_systems,@bob_physics",
                "--cut",
                "@ivan_dormant",
                "--never-touch",
                "@heidi_brand",
                "--known",
                "@frank_cryptic",
                "--json",
            ]
        )
        == 0
    )
    dc = json.loads(capsys.readouterr().out)
    assert dc["total"] == 4
    assert dc["recorded"]["keep"] == 2
    assert dc["recorded"]["cut"] == 1
    assert "never_touch" not in dc["recorded"]
    assert dc["ignored_never_touch"] == ["@heidi_brand"]
    assert dc["recorded"]["known_identity"] == 1
