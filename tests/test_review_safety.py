"""Run, judge and model regressions. All data is synthetic and isolated."""

import csv
import json
from pathlib import Path

import pytest
from conftest import write_json

from followscore.cli import main
from followscore.model import LogisticModel
from followscore.store import Store

A, B = "85011", "85012"
H = "fixture_owner"
CUT = {"suggested_bucket": "Likely cut", "confidence": 0.97}


@pytest.fixture
def call(tmp_path, capsys):
    def invoke(*args, code=0):
        result = main(["--data-dir", str(tmp_path), *map(str, args)])
        captured = capsys.readouterr()
        assert result == code, (captured.err, captured.out)
        if code:
            return captured.err
        return json.loads(captured.out)

    return invoke


def fixture_accounts(call, root, count=3):
    profiles = [{"id": A, "username": H}, {"id": B, "username": "fixture_second"}]
    posts = [
        {
            "id": uid + str(i),
            "author_id": uid,
            "text": f"Linux compiler {i}",
            "created_at": "2026-03-01",
        }
        for i in range(count)
        for uid in (A, B)
    ]
    call(
        "ingest",
        "--following",
        write_json(root / "profiles.json", profiles),
        "--snapshot-at",
        "2026-03-01",
        "--account-posts",
        write_json(root / "posts.json", posts),
    )
    return call("score", "--run-id", "baseline")


def test_judgment_never_moves_to_new_handle_owner(call, tmp_path):
    fixture_accounts(call, tmp_path)
    batch = call("judge-export", "--bucket", "Likely keep", "--limit", "1", "--format", "json")
    target = batch["accounts"][0]
    assert target["user_id"] == A and target["evidence_id"]
    profiles = [{"id": A, "username": "fixture_changed"}, {"id": B, "username": H}]
    call(
        "ingest",
        "--following",
        write_json(tmp_path / "update.json", profiles),
        "--snapshot-at",
        "2026-04-01",
    )
    response = write_json(tmp_path / "labels.json", [{"handle": H, **CUT}])
    result = call("judge-import", response, "--run-id", "baseline")
    assert result["imported"] == 0 and result["unresolved"] == [H]
    call("score", "--judge-labels", response, code=2)
    write_json(response, [{"user_id": A, "evidence_id": target["evidence_id"], **CUT}])
    assert call("judge-import", response, "--run-id", "baseline")["imported"] == 1
    assert call("score")["judge_labels_used"] == 1
    with Store(tmp_path / "followscore.db") as store:
        assert {r["user_id"]: r["bucket"] for r in store.scores(store.latest_run_id())} == {
            A: "Likely cut",
            B: "Likely keep",
        }


def test_only_exported_ids_and_evidence_are_accepted(call, tmp_path):
    fixture_accounts(call, tmp_path)
    batch = call("judge-export", "--bucket", "Likely keep", "--limit", "1", "--format", "json")
    target = batch["accounts"][0]
    assert target["user_id"] == A
    path = write_json(tmp_path / "labels.json", {B: CUT})
    result = call("judge-import", path)
    assert result["imported"] == 0 and result["unresolved"] == [B]
    assert "Unresolved" in call("score", "--judge-labels", path, code=2)
    write_json(path, {A: CUT})
    assert "evidence" in call("judge-import", path, code=2)
    write_json(path, {A: {**CUT, "evidence_id": target["evidence_id"]}})
    assert call("score", "--judge-labels", path)["judge_labels_used"] == 1


@pytest.mark.parametrize("count", [0, 1, 2])
def test_insufficient_evidence_rejected_by_both_import_paths(call, tmp_path, count):
    fixture_accounts(call, tmp_path, count)
    batch = call("judge-export", "--bucket", "Likely keep,Ask,Likely cut", "--format", "json")
    assert batch["accounts"] == []
    labels = write_json(tmp_path / "labels.json", {A: CUT})
    assert "posts" in call("judge-import", labels, code=2)
    assert "posts" in call("score", "--judge-labels", labels, code=2)
    with Store(tmp_path / "followscore.db") as store:
        assert not store.judge_labels()


def test_changed_evidence_requires_new_review(call, tmp_path):
    fixture_accounts(call, tmp_path)
    target = call("judge-export", "--bucket", "Likely keep", "--format", "json")["accounts"][0]
    labels = write_json(
        tmp_path / "labels.json", {A: {**CUT, "evidence_id": target["evidence_id"]}}
    )
    assert call("judge-import", labels)["imported"] == 1
    assert call("score")["plan"]["confident_cuts"] == 1
    posts = [
        {"id": f"742{i}", "author_id": A, "text": f"Linux news {i}", "created_at": "2026-05-01"}
        for i in range(5)
    ]
    call("ingest", "--account-posts", write_json(tmp_path / "new.json", posts))
    result = call("score")
    assert result["judge_labels_used"] == result["plan"]["confident_cuts"] == 0
    assert result["stale_judge_labels"] == 1
    assert "Stale" in call("judge-import", labels, code=2)
    assert "Stale" in call("score", "--judge-labels", labels, code=2)


def test_legacy_post_flags_and_stale_review(call, tmp_path):
    with Store(tmp_path / "followscore.db") as store:
        store.save_score("old", A, {"cached_post_count": 0}, None, "Likely cut", "test")
        store.set_meta("latest_run_id", "old")
        store.set_meta("schema_version", "3")
    assert "score" in call("next-batch", "--json", code=2)
    report = call("report")
    assert "Unresolved pending post lookup (1)" in Path(report["markdown"]).read_text()
    with Path(report["csv"]).open() as fh:
        assert next(csv.DictReader(fh))["needs_posts"] == "True"
    call("score")
    assert "Legacy" in call("next-batch", "--run-id", "old", "--json", code=2)


def test_mock_cannot_promote_or_clear_stale_actionable_run(call, tmp_path):
    fixture_accounts(call, tmp_path)
    verdict = write_json(tmp_path / "real.json", {A: CUT})
    call("judge-import", verdict)
    call("score", "--judge", "mock")
    assert "out of date" in call("next-batch", "--json", code=2)
    real = call("score")
    mock = call("score", "--judge", "mock")
    assert mock["mock"] and not real["mock"]
    assert call("next-batch", "--json")["run_id"] == real["run_id"]
    assert "Mock" in call("next-batch", "--run-id", mock["run_id"], "--json", code=2)
    assert "Mock" in call("judge-export", "--run-id", mock["run_id"], code=2)
    assert "Mock" in call("needs-posts", "--run-id", mock["run_id"], code=2)
    assert "Mock" in call("judge-import", verdict, "--run-id", mock["run_id"], code=2)
    report = call("report", "--run-id", mock["run_id"])
    assert report["mock"]
    with Path(report["csv"]).open() as fh:
        assert all(r["mock"] == "True" for r in csv.DictReader(fh))


@pytest.mark.parametrize(
    "args",
    [["needs-posts", "--json"], ["judge-export", "--format", "json"], ["next-batch", "--json"]],
)
def test_unknown_run_differs_from_empty_run(call, args):
    call("score", "--run-id", "empty")
    assert call(*args, "--run-id", "empty")["accounts"] == []
    assert "Unknown" in call(*args, "--run-id", "typo", code=2)


@pytest.fixture
def model_path(call, tmp_path):
    ids = [str(72000 + i) for i in range(20)]
    with Store(tmp_path / "followscore.db") as s:
        for i, uid in enumerate(ids):
            s.upsert_account({"id": uid, "username": f"fixture_{i}"}, "2025-01-01")
            for j in range(3):
                s.upsert_account_post(
                    uid + str(j),
                    uid,
                    text="Linux" if i < 10 else "giveaways",
                    created_at="2025-02-01",
                )
            s.add_decision("keep" if i < 10 else "cut", user_id=uid, decided_at="2025-02-02")
        s.add_snapshot(ids, "2026-04-01")
    call("train")
    assert not call("score")["cold_start"]
    return tmp_path / "model.json"


def test_feature_definitions_require_retraining_but_execution_limits_do_not(call, model_path):
    config = model_path.parent / "config"
    config.mkdir()
    policy = config / "policy.yaml"
    policy.write_text("execution:\n  max_per_15m: 12\n")
    assert not call("score")["cold_start"]
    policy.write_text("signals:\n  post_weight: 0.1\n")
    assert call("score")["cold_start"] and call("doctor", "--json")["cold_start"]
    call("train")
    assert not call("score")["cold_start"]


def test_off_topic_weight_change_with_identical_feature_names(call, model_path):
    config = model_path.parent / "config"
    config.mkdir()
    interests = config / "interests.yaml"
    spec = "off_topic:\n  fixture:\n    patterns: [giveaways]\n    weight: "
    interests.write_text(spec + "10\n")
    call("train")
    assert not call("score")["cold_start"]
    interests.write_text(spec + "0.1\n")
    assert call("score")["cold_start"]
    call("train")
    assert not call("score")["cold_start"]


@pytest.mark.parametrize("l2", ["nan", "inf", "-0.1"])
def test_failed_training_preserves_working_model(call, model_path, l2):
    before = model_path.read_bytes()
    assert "L2" in call("train", "--l2", l2, code=2)
    assert model_path.read_bytes() == before


@pytest.mark.parametrize(
    ("key", "value"), [("coef", [1.0]), ("scale", None), ("intercept", float("nan")), ("mean", [])]
)
def test_malformed_model_falls_back_to_cold_start(call, model_path, key, value):
    raw = json.loads(model_path.read_text())
    write_json(model_path, {**raw, key: value})
    assert call("doctor", "--json")["cold_start"]
    assert call("score")["cold_start"]


def test_zero_scale_rejected_before_save_and_on_load(call, model_path):
    data = model_path.read_bytes()
    model = LogisticModel.load(model_path)
    model.scaler.scale_[0] = 0.0
    with pytest.raises(ValueError, match="scale"):
        model.save(model_path)
    assert model_path.read_bytes() == data
    write_json(model_path, model.to_dict())
    assert call("score")["cold_start"]


def test_atomic_publish_failure_keeps_previous_model(monkeypatch, model_path):
    before = model_path.read_bytes()
    model = LogisticModel.load(model_path)

    def fail(source, destination):
        assert destination == model_path
        raise OSError("simulated failure")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError, match="simulated failure"):
        model.save(model_path)
    assert model_path.read_bytes() == before
