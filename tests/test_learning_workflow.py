"""CLI integration using invented private stores only."""

import io
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from followscore.cli import main
from followscore.config import load_config
from followscore.features import training_rows
from followscore.model import VARIANTS
from followscore.store import SCHEMA_VERSION, Store

A, B = "71000", "71001"


@pytest.fixture
def data(tmp_path):
    root = tmp_path / "original"
    config = root / "config"
    config.mkdir(parents=True)
    (config / "policy.yaml").write_text("model:\n  folds: 3\n  min_labels_per_class: 3\n")
    with Store(root / "followscore.db") as store:
        ids = [str(int(A) + i) for i in range(24)]
        for i, uid in enumerate(ids):
            store.upsert_account(
                {"id": uid, "username": f"fixture_{i}", "followers_count": 5 if i % 2 else 50},
                "2024-01-01",
            )
            for j in range(3):
                store.upsert_account_post(
                    uid + str(j),
                    uid,
                    created_at="2024-02-01",
                    text=("Linux" if i % 2 else "weekend") + f" {j}",
                )
            if i >= 6:
                store.add_decision(
                    "keep" if i % 2 else "cut", user_id=uid, decided_at=f"2024-03-{i // 2:02d}"
                )
        store.add_snapshot(ids, "2024-04-01")
    return root


@pytest.fixture
def call(capsys, monkeypatch, data):
    def invoke(*args, code=0, stdin=None, root=data):
        if stdin is not None:
            monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(stdin)))
        status = main(["--data-dir", str(root), *map(str, args)])
        seen = capsys.readouterr()
        assert status == code, (seen.err, seen.out)
        if code and not seen.out:
            return seen.err
        return json.loads(seen.out)

    return invoke


def test_audit_and_evaluate_never_modify_source(call, data):
    source = data / "followscore.db"
    before = source.read_bytes()
    report = call("audit")
    assert report["labels"]["reconstructed"] == 18 and report["ready_to_train"]
    assert report["saved_model"] is None
    assert not call("audit", "--observed-only")["ready_to_train"]
    evaluated = call("evaluate", "--json")
    assert set(evaluated["variants"]) == set(VARIANTS)
    assert source.read_bytes() == before
    assert not (data / "model.json").exists()
    for metrics in evaluated["variants"].values():
        assert metrics["tested"] == 18 and metrics["chronological"]["tested"] == 12
        assert metrics["baseline_brier"] == 0.25
        assert "oof" not in metrics
    call("train")
    model = data / "model.json"
    before = model.read_bytes()
    assert call("evaluate")["previous_model"]["training_counts"] == [9, 9]
    assert call("train", "--observed-only", "--json", code=2)["labels"]["eligible"] == 0
    assert model.read_bytes() == before


@pytest.mark.parametrize("variant", VARIANTS)
def test_selected_model_survives_reload_and_report(call, data, variant):
    trained = call("train", "--variant", variant)
    assert trained["metrics"]["chronological"]["windows"]
    assert trained["variant"] == variant
    score = call("score")
    assert score["model_variant"] == variant and score["calibration"] in {"sigmoid", "prevalence"}
    assert not score["cold_start"]
    report = Path(call("report")["markdown"]).read_text()
    assert "Chronological validation" in report and "baseline_brier" in report
    path = data / "model.json"
    model = json.loads(path.read_text())
    del model["calibration"]
    path.write_text(json.dumps(model))
    assert call("score")["cold_start"]


def test_blind_sample_and_verified_observed_labels(call, data):
    call("review-sample", code=2)
    call("score")
    sample = call("review-sample", "--seed", 17, "--limit", 6)
    assert sample == call("review-sample", "--seed", 17, "--limit", 6)
    assert sample["population"] == 6
    assert all(not {"bucket", "keep_prob", "decision"}.intersection(r) for r in sample["accounts"])
    results = [
        {
            "user_id": r["user_id"],
            "evidence_id": r["evidence_id"],
            "decision": "keep" if int(r["user_id"]) % 2 else "cut",
        }
        for r in sample["accounts"]
    ]
    bad = [*results[:-1], {**results[-1], "evidence_id": "stale"}]
    assert "Stale" in call("decide", "--json-stdin", stdin=bad, code=2)
    assert call("audit")["labels"]["observed"] == 0
    assert call("decide", "--json-stdin", stdin=results)["total"] == 6
    assert call("review-sample")["accounts"] == []
    assert call("train", "--observed-only")["labels"]["eligible"] == 6
    assert not call("score")["cold_start"]
    with Store(data / "followscore.db") as store:
        store.conn.execute("DELETE FROM decision_evidence WHERE origin='observed'")
    assert call("score")["cold_start"]


def test_changed_post_and_protect_excluded_from_sample(call, data):
    call("decide", "--known", B)
    call("score")
    accounts = call("review-sample")["accounts"]
    assert len(accounts) == 5 and B not in {r["user_id"] for r in accounts}
    with Store(data / "followscore.db") as store:
        store.upsert_account_post("extra", A, text="new post", created_at="2024-05-01")
    example = next(r for r in accounts if r["user_id"] == A)
    assert "Stale" in call(
        "decide", "--json-stdin", stdin=[{**example, "decision": "keep"}], code=2
    )
    assert "positive" in call("review-sample", "--limit", 0, code=2)


def test_judge_metrics_only_use_prior_verdict_with_same_excerpts(call, data):
    call("score")
    batch = call("judge-export", "--bucket", "Likely cut,Likely keep,Ask", "--format", "json")
    ids = {a["user_id"]: a["evidence_id"] for a in batch["accounts"]}
    labels = [
        {"user_id": uid, "evidence_id": ids[uid], "suggested_bucket": verdict, "confidence": 0.9}
        for uid, verdict in [(A, "Likely cut"), (B, "Ask"), ("71002", "Likely cut")]
    ]
    assert call("judge-import", "-", stdin=labels)["imported"] == 3
    with Store(data / "followscore.db") as store:
        store.upsert_account_post("extra", "71002", created_at="2024-04-01", text="different")
    call("decide", "--cut", f"{A},{B},71002")
    with Store(data / "followscore.db") as store:
        store.save_judge_label(A, "later", {"suggested_bucket": "Protect"}, None)
    judge = call("audit")["judge"]
    assert judge["compared"] == 1 and judge["agreement"] == 1.0 and judge["abstained"] == 1
    assert judge["changed_evidence"] == 1 and judge["confidence_vs_agreement"][0]["n"] == 1


def test_rebuild_legacy_store_in_new_directory_preserves_source_and_queue(call, data):
    source = data / "followscore.db"
    with Store(source) as s:
        s.queue_add(A, "fixture_0")
        token = s.reserve_accounts([A], "2030-01-01")
        s.queue_add_event("rate_limited", occurred_at="2024-04-02")
        s.add_decision("keep", user_id="handle:fixture", decided_at="2024-03-01")
        s.set_meta("schema_version", "6")
        s.conn.execute("DROP TABLE decision_evidence")
    before = source.read_bytes()
    assert call("audit")["labels"]["missing_evidence"] == 18
    assert source.read_bytes() == before
    target = data.parent / "candidate"
    result = call("rebuild", "--out", target)
    assert result["reconstructed"] == 18 and result["labels"]["invalid_id"] == 1
    assert source.read_bytes() == before
    assert not (target / "model.json").exists()
    assert load_config(target / "config").policy["model"]["folds"] == 3
    with Store(target / "followscore.db") as store:
        assert store.get_meta("schema_version") == str(SCHEMA_VERSION)
        assert store.reservation_id(A) == token and len(store.queue_events()) == 1
        assert store.get_meta("scores_stale") == "1"
        assert not store.conn.execute("PRAGMA foreign_key_check").fetchall()
    assert call("train", root=target)["labels"]["eligible"] == 18
    assert "new sibling" in call("rebuild", "--out", target, code=2)
    assert "new sibling" in call("rebuild", "--out", data / "candidate", code=2)
    with closing(sqlite3.connect(source)) as conn:
        assert (
            conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0] == "6"
        )


def test_rebuild_reconstructs_dated_history_but_preserves_observed_decisions(call, data):
    call("decide", "--keep", A)
    raw = data.parent / "raw"
    raw.mkdir()
    posts = [
        {"id": str(96000 + i), "author_id": uid, "text": "fixture new", "created_at": "2024-02-23"}
        for i, uid in enumerate([A, "71006"])
    ]
    (raw / "timeline.json").write_text(json.dumps(posts))
    target = data.parent / "new"
    call("rebuild", "--out", target, "--raw-dir", raw)
    with Store(target / "followscore.db") as s:
        rows = training_rows(s, load_config())[0]
        counts = {f.user_id: f.cached_post_count for f in rows}
        assert counts[A] == 3 and counts["71006"] == 4


def test_failed_rebuild_does_not_publish_candidate_or_change_source(call, data):
    raw = data.parent / "raw"
    raw.mkdir()
    (raw / "following.json").write_text("malformed")
    before = (data / "followscore.db").read_bytes()
    target = data.parent / "new"
    call("rebuild", "--out", target, "--raw-dir", raw, code=2)
    assert not target.exists() and (data / "followscore.db").read_bytes() == before


def test_constant_candidate_never_replaces_working_model(call, data):
    model = data / "model.json"
    call("train")
    original = model.read_bytes()
    with Store(data / "followscore.db") as store:
        for i in range(12):
            uid = str(94000 + i)
            store.upsert_account({"id": uid, "username": f"fixture_other_{i}"}, "2024-01-01")
            for j in range(3):
                store.upsert_account_post(
                    uid + str(j), uid, text="weekend", created_at="2024-02-01"
                )
            store.add_decision(
                "keep" if i < 3 else "cut", user_id=uid, observed=True, decided_at="2024-03-01"
            )
    result = call("train", "--observed-only")
    assert result["cold_start_recommended"] and result["activation_warning"]
    assert Path(result["model"]).name == "model.candidate.json" and model.read_bytes() == original
    assert Path(result["metrics_path"]).name == "train_metrics.candidate.json"
    assert not call("score")["cold_start"]
    model.write_bytes(Path(result["model"]).read_bytes())
    assert call("score")["cold_start"]


def test_baseline_and_metadata_validation(call, data):
    call("train")
    model = data / "model.json"
    raw = json.loads(model.read_text())
    raw["metrics"]["baseline_brier"] = raw["metrics"]["oof_brier"]
    model.write_text(json.dumps(raw))
    assert call("score")["cold_start"]
    raw["metrics"] = ["unexpected"]
    model.write_text(json.dumps(raw))
    assert call("audit")["saved_model"] == {"invalid": True}
    assert call("score")["cold_start"]


def test_rebuild_refuses_missing_store_and_repo_destination(call, data):
    assert "does not exist" in call("audit", root=data / "absent", code=2)
    assert "does not exist" in call(
        "rebuild", "--out", data.parent / "other", root=data / "absent", code=2
    )
    if (Path.cwd() / ".git").exists():
        assert "outside" in call("rebuild", "--out", Path.cwd() / "private-example", code=2)
    assert not (data / "absent").exists()


def test_v6_timeline_provenance_backfill(call, data):
    source = data / "followscore.db"
    with Store(source) as s:
        s.set_meta("schema_version", "6")
        s.conn.execute("UPDATE account_posts SET source='account_posts' WHERE user_id=?", (A,))
        s.conn.execute("ALTER TABLE account_posts DROP COLUMN on_timeline")
    with Store(source) as s:
        assert all(p["on_timeline"] for p in s.account_posts(A))
        assert not any(p["on_timeline"] for p in s.account_posts(B))


def test_optional_judge_ratings_are_checked_and_summarized(call):
    call("score")
    batch = call("judge-export", "--bucket", "Ask,Likely cut,Likely keep", "--format", "json")
    target = next(a for a in batch["accounts"] if a["user_id"] == A)
    label = {
        "user_id": A,
        "evidence_id": target["evidence_id"],
        "suggested_bucket": "Likely keep",
        "confidence": 0.93,
        "topic_fit": 0.7,
        "originality": 0.2,
        "signal_to_noise": 0.65,
    }
    for bad in (True, 2, float("nan")):
        assert "topic_fit" in call("judge-import", "-", stdin=[{**label, "topic_fit": bad}], code=2)
    call("judge-import", "-", stdin=[label])
    call("decide", "--keep", A)
    metrics = call("audit")["judge"]
    assert metrics["ratings_by_decision"]["keep"]["topic_fit"] == {"n": 1, "mean": 0.7}
    assert metrics["ratings_by_decision"]["cut"] == {}
