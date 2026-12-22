import csv
import json
from pathlib import Path

from followscore.cli import main


def test_cli_end_to_end(raw_dir: Path, tmp_path: Path, capsys, dated_posts) -> None:
    data = tmp_path / "private"
    base = ["--data-dir", str(data)]
    assert main([*base, "init"]) == 0
    assert (data / "followscore.db").exists()
    assert (data / "config" / "interests.yaml").exists()

    assert (
        main(
            [
                *base,
                "ingest",
                "--following",
                str(raw_dir / "following_old.jsonl"),
                "--snapshot-at",
                "2026-11-15T00:00:00Z",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                *base,
                "ingest",
                "--following",
                str(raw_dir / "following_current.jsonl"),
                "--snapshot-at",
                "2026-12-10T00:00:00Z",
                "--likes",
                str(raw_dir / "likes.json"),
                "--bookmarks",
                str(raw_dir / "bookmarks.json"),
                "--posts",
                str(raw_dir / "posts.json"),
                "--readwise-highlights",
                str(raw_dir / "highlights.json"),
                "--reader-docs",
                str(raw_dir / "reader_docs.json"),
                "--readwise-dm-saves",
                str(raw_dir / "dm_saves.json"),
                "--account-posts",
                str(dated_posts),
                "--decisions",
                str(raw_dir / "decisions.csv"),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert main([*base, "stats"]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["following_count"] == 9
    assert stats["training_labels"]["negatives_missing_bio"] == 0
    assert stats["tables"]["engagements"] > 0

    assert main([*base, "train"]) == 0
    trained = json.loads(capsys.readouterr().out)
    assert trained["labels"]["positives"] == 2
    assert (data / "model.json").exists()

    assert main([*base, "score", "--run-id", "test-run", "--judge", "mock"]) == 0
    scored = json.loads(capsys.readouterr().out)
    assert sum(scored["buckets"].values()) == 9
    assert scored["plan"]["following_count"] == 9

    out = tmp_path / "reports"
    assert main([*base, "report", "--out", str(out)]) == 0
    md = (out / "test-run.md").read_text(encoding="utf-8")
    assert "Likely cut" in md and "Protect" in md
    rows = list(csv.DictReader((out / "test-run.csv").open(encoding="utf-8")))
    assert len(rows) == 9
    assert {r["bucket"] for r in rows} <= {"Protect", "Likely keep", "Ask", "Likely cut"}


def test_cli_report_without_run(tmp_path: Path) -> None:
    assert main(["--data-dir", str(tmp_path / "empty"), "report"]) == 2
