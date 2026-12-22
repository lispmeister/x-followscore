"""Synthetic scale checks. FOLLOWSCORE_BENCHMARK=1 selects the larger workload."""

import json
import os
from collections import Counter
from datetime import UTC, datetime, timedelta, timezone
from time import perf_counter

from conftest import write_json

from followscore.cli import main
from followscore.config import load_config
from followscore.features import build_features
from followscore.ingest import ingest_account_posts, ingest_dms, ingest_following
from followscore.policy import LIKELY_CUT, LIKELY_KEEP, PROTECT, classify
from followscore.queue import budget
from followscore.store import Store

LARGE = os.getenv("FOLLOWSCORE_BENCHMARK") == "1"
NOW = datetime(2026, 11, 5, 12, 0, tzinfo=UTC)


def test_ingest_and_score_synthetic_accounts(tmp_path):
    size = 4000 if LARGE else 320
    stamp = NOW.isoformat()
    profiles = [
        {"id": str(880000 + i), "username": f"fixture_{i}", "protected": i % 4 < 2}
        for i in range(size)
    ]
    following = write_json(tmp_path / "following.json", profiles)
    dms = write_json(
        tmp_path / "messages.json", [{"handle": p["username"], "ts": stamp} for p in profiles[::4]]
    )
    posts = write_json(
        tmp_path / "posts.json",
        [
            {
                "id": f"{p['id']}{j}",
                "author_id": p["id"],
                "text": f"Linux compiler notes {j}",
                "created_at": stamp,
            }
            for p in profiles
            for j in range(5)
        ],
    )
    cfg = load_config(tmp_path)
    with Store(tmp_path / "scale.db") as store:
        start = perf_counter()
        assert ingest_dms(store, dms) == size // 4
        ingest_following(store, following, stamp)
        assert ingest_dms(store, dms) == 0
        assert ingest_account_posts(store, posts)["stored"] == 5 * size
        store.commit()
        imported = perf_counter()
        features = build_features(store, cfg, now=NOW)
        buckets = Counter(classify(f, cfg, None).bucket for f in features.values())
        scored = perf_counter()
        assert buckets == {PROTECT: size // 4, LIKELY_CUT: size // 4, LIKELY_KEEP: size // 2}
        assert all(f.cached_post_count == 5 for f in features.values())
        print(
            f"{size} accounts, {5 * size} posts, import {imported - start:.3f}s, "
            f"features and buckets {scored - imported:.3f}s"
        )


def test_budget_ignores_archived_events(store):
    size = 50000 if LARGE else 5000
    store.conn.executemany(
        "INSERT INTO unfollow_queue(user_id,status,added_at,updated_at) VALUES(?,'done',?,?)",
        ((str(900000 + i), NOW.isoformat(), NOW.isoformat()) for i in range(size)),
    )
    for i in range(size):
        store.queue_add_event(
            "unfollowed" if i % 20 else "rate_limited",
            occurred_at=(NOW - timedelta(days=2, minutes=i)).isoformat(),
        )
    store.queue_add_event("unfollowed", occurred_at=(NOW - timedelta(hours=1)).isoformat())
    offset = timezone(timedelta(hours=-5))
    recent = (NOW - timedelta(minutes=5)).astimezone(offset)
    store.queue_add_event("unfollowed", occurred_at=recent.isoformat())
    store.queue_add_event("rate_limited", occurred_at=recent.isoformat(), detail="latest")
    store.queue_add_event("rate_limited", occurred_at=(NOW - timedelta(hours=4)).isoformat())
    # Count SQLite work, since a wall-clock limit would depend on the CI machine.
    steps = 0

    def progress():
        nonlocal steps
        steps += 1
        return 0

    store.conn.set_progress_handler(progress, 1)
    try:
        start = perf_counter()
        status = budget(store, {}, NOW)
        elapsed = perf_counter() - start
    finally:
        store.conn.set_progress_handler(None, 0)
    print(
        f"{size} archived events and {size} completed queue rows, "
        f"budget {elapsed:.4f}s, {steps} SQLite instructions"
    )
    assert status["done"] == size
    assert status["unfollowed_last_15m"] == status["unfollowed_last_60m"] == 1
    assert status["last_rate_limited"]["detail"] == "latest"
    assert status["backoff_until"] == (NOW + timedelta(minutes=175)).isoformat()
    assert steps < 5000, "queue budget scanned the archived event history"


def test_skewed_training_and_baseline_fallback(tmp_path, capsys):
    """No label signal. A low base rate alone must not trigger model cuts."""
    n, keeps = (1952, 117) if LARGE else (200, 12)
    start = perf_counter()
    with Store(tmp_path / "followscore.db") as store:
        ids = [str(890000 + i) for i in range(n)]
        for i, uid in enumerate(ids):
            store.upsert_account({"id": uid, "username": f"fixture_{i}"}, "2024-01-01")
            for j in range(3):
                store.upsert_account_post(
                    uid + str(j), uid, created_at="2024-02-01", text=f"fixture note {j}"
                )
            day = datetime(2024, 3, 1, tzinfo=UTC) + timedelta(days=i % 40)
            store.add_decision(
                "keep" if (i * 101) % n < keeps else "cut", user_id=uid, decided_at=day.isoformat()
            )
        store.add_snapshot(ids, "2024-05-01")
    prefix = ["--data-dir", str(tmp_path)]
    assert main([*prefix, "evaluate"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["labels"]["positives"] == keeps
    for metrics in report["variants"].values():
        assert metrics["tested"] == n and 0 < metrics["chronological"]["tested"] < n
        assert abs(metrics["baseline_brier"] - metrics["oof_brier"]) < 1e-9
        assert metrics["oof_brier"] < metrics["raw_brier"]
    assert main([*prefix, "train"]) == 0
    assert "constant" in json.loads(capsys.readouterr().out)["activation_warning"]
    assert main([*prefix, "score"]) == 0
    assert json.loads(capsys.readouterr().out)["cold_start"]
    print(
        f"{n} decisions, {keeps} keeps. Evaluate, train and score in {perf_counter() - start:.3f}s"
    )
