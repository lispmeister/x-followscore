"""Private, offline training diagnostics and side-by-side evaluation."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import yaml

from .config import Config, db_path
from .evidence import reconstruct_history
from .features import AccountFeatures, training_rows
from .identity import valid_user_id
from .ingest import ingest_raw_dir
from .judge import evidence_id, valid_confidence
from .model import LogisticModel, calibration_table, cross_validate
from .policy import LIKELY_CUT, LIKELY_KEEP, PROTECT
from .store import Store, copy_source


def judge_metrics(rows: list[AccountFeatures], labels: list[int]) -> dict[str, Any]:
    """Compare actual pre-decision verdicts only when the excerpts still agree."""
    correct, confidence = [], []
    ratings = {"keep": {}, "cut": {}}
    stale = abstained = 0
    for f, label in zip(rows, labels, strict=True):
        j = f.prior_judge
        if not j:
            continue
        if j.get("evidence_id") != evidence_id(f.user_id, f.recent_posts):
            stale += 1
            continue
        for axis in ("topic_fit", "originality", "signal_to_noise"):
            if valid_confidence(j.get(axis)):
                ratings["keep" if label else "cut"].setdefault(axis, []).append(j[axis])
        bucket = j.get("suggested_bucket")
        if bucket not in {LIKELY_KEEP, PROTECT, LIKELY_CUT} or not valid_confidence(
            j.get("confidence")
        ):
            abstained += 1
            continue
        correct.append(int((bucket in (PROTECT, LIKELY_KEEP)) == bool(label)))
        confidence.append(j["confidence"])
    return {
        "compared": len(correct),
        "changed_evidence": stale,
        "abstained": abstained,
        "agreement": sum(correct) / len(correct) if correct else None,
        "ratings_by_decision": {
            kind: {
                axis: {"n": len(vals), "mean": sum(vals) / len(vals)}
                for axis, vals in group.items()
            }
            for kind, group in ratings.items()
        },
        "confidence_vs_agreement": calibration_table(np.array(correct), np.array(confidence)),
    }


def audit(store: Store, cfg: Config, *, observed_only: bool = False) -> dict[str, Any]:
    rows, labels, _, info = training_rows(store, cfg, observed_only=observed_only)
    counts = {}
    for table in ("accounts", "engagements", "readwise_saves"):
        ids = store.conn.execute(f"SELECT user_id FROM {table}")
        counts[table] = sum(not valid_user_id(row[0]) for row in ids)
    minimum = int(cfg.policy_get("model", "min_labels_per_class"))
    return {
        "labels": info,
        "observed_only": observed_only,
        "ready_to_train": min(info["positives"], info["negatives"]) >= minimum,
        "missing_or_invalid_ids": counts,
        "legacy_judge_labels": sum(not j.get("evidence_id") for j in store.judge_labels().values()),
        "judge": judge_metrics(rows, labels),
    }


def validate_variant(x, y, w, names, rows, cfg, variant, l2, folds, seed):
    params = dict(sample_weight=w, l2=l2, folds=folds, seed=seed, variant=variant)
    metrics = cross_validate(x, y, names, **params)
    times = [f.decided_at for f in rows]
    metrics["chronological"] = cross_validate(
        x,
        y,
        names,
        **params,
        dates=times,
        half_life_days=float(cfg.policy_get("recency", "decision_half_life_days")),
    )
    return metrics


def summary_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Keep row-level held-out predictions out of saved model and report metadata."""
    return {
        k: summary_metrics(v) if k == "chronological" else v
        for k, v in metrics.items()
        if k not in {"oof", "calibration", "windows"}
    }


def previous_metrics(data: Path) -> dict[str, Any] | None:
    path = data / "model.json"
    if not path.is_file():
        return None
    try:
        model = LogisticModel.load(path)
        return {
            "variant": model.variant,
            "training_counts": model.training_counts,
            "metrics": summary_metrics(model.metrics),
        }
    except (ValueError, TypeError, KeyError, OverflowError):
        return {"invalid": True}


def activation_warning(model: LogisticModel, minimum: int) -> str | None:
    if not model.training_counts or min(model.training_counts) < minimum:
        return f"model lacks evidence of {minimum} eligible training labels per class"
    if model.calibration is None:
        return "model.json lacks probability calibration"
    if model.calibration["method"] != "sigmoid" or model.calibration["slope"] <= 0:
        return "calibration supports only a constant prevalence estimate"
    loss = model.metrics.get("oof_brier")
    baseline = model.metrics.get("baseline_brier")
    if not (valid_confidence(loss) and valid_confidence(baseline) and loss < baseline):
        return "cross-validated Brier score did not beat the prevalence baseline"
    return None


def rebuild(data: Path, cfg: Config, out: Path, raw_dir: str | None) -> dict[str, Any]:
    """Build a private candidate without opening the original for migration or writes."""
    out = out.expanduser().resolve()
    if any((parent / ".git").exists() for parent in out.parents):
        raise ValueError("Choose a private destination outside the repository")
    if out.exists() or out.is_relative_to(data.resolve()):
        raise ValueError("Choose a new sibling directory for the candidate")
    if not db_path(data).is_file():
        raise ValueError("Source database does not exist")
    if raw_dir and not Path(raw_dir).is_dir():
        raise ValueError("Archive directory does not exist")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".followscore-") as directory:
        stage = Path(directory) / "candidate"
        stage.mkdir(mode=0o700)
        report = _prepare_candidate(data, cfg, stage, raw_dir)
        if out.exists():
            raise ValueError("Destination already exists")
        stage.rename(out)
    return {"candidate": str(out), **report}


def _prepare_candidate(data: Path, cfg: Config, out: Path, raw_dir: str | None) -> dict[str, Any]:
    with closing(sqlite3.connect(db_path(out))) as candidate:
        copy_source(db_path(data), candidate)
    config = out / "config"
    config.mkdir()
    for name, value in (("interests", cfg.interests), ("policy", cfg.policy)):
        (config / f"{name}.yaml").write_text(
            yaml.safe_dump(value, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
    with Store(db_path(out)) as store:
        store.conn.execute("BEGIN IMMEDIATE")
        if raw_dir:
            ingest_raw_dir(store, raw_dir)
        count = reconstruct_history(store.conn)
        store.invalidate_scores()
        if (
            store.conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
            or store.conn.execute("PRAGMA foreign_key_check").fetchone()
        ):
            raise ValueError("Candidate failed SQLite integrity checks")
        return {
            "reconstructed": count,
            "original_model": previous_metrics(data),
            **audit(store, cfg),
        }
