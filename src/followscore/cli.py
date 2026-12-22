"""followscore command-line interface.

Commands:
  init, ingest, audit, rebuild, evaluate, train, score, report, stats,
  needs-posts, judge-export, judge-import, decide, next-batch, review-sample, doctor,
  queue (add, list, status, next, done, rate-limit, remove).

All private data is read from and written to FOLLOWSCORE_DATA_DIR (or
--data-dir). Private config is auto-discovered from FOLLOWSCORE_CONFIG_DIR or
$FOLLOWSCORE_DATA_DIR/config/. The CLI only reads local files and never
contacts X or Readwise.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from . import __version__
from .config import (
    PACKAGED_CONFIG_DIR,
    REPO_CONFIG_DIR,
    Config,
    data_dir,
    db_path,
    load_config,
)
from .features import (
    AccountFeatures,
    build_features,
    feature_signature,
    model_feature_names,
    model_vector,
    training_rows,
)
from .identity import handle_token, identifier, valid_user_id
from .ingest import (
    STATUS_MAP,
    ingest_account_posts,
    ingest_activity,
    ingest_decisions,
    ingest_dms,
    ingest_following,
    ingest_handle_list,
    ingest_posts,
    ingest_raw_dir,
    ingest_reader_docs,
    ingest_readwise_dm_saves,
    ingest_readwise_highlights,
    parse_time,
    set_live_following,
)
from .judge import (
    JUDGE_OUTPUT_SCHEMA,
    MockJudge,
    account_summary,
    build_rubric_prompt,
    evidence_id,
    parse_judge_response,
    run_judge,
    select_few_shots,
)
from .learning import (
    activation_warning,
    audit,
    judge_metrics,
    previous_metrics,
    rebuild,
    summary_metrics,
    validate_variant,
)
from .model import VARIANTS, LogisticModel
from .policy import ASK, LIKELY_CUT, MIN_REVIEW_POSTS, PROTECT, classify, following_count, plan_cuts
from .queue import (
    budget,
    execution_policy,
    mark_done,
    public_row,
    read_target_file,
    reserve_next,
    resolve_target,
)
from .report import render_markdown, sort_scores, write_csv, write_markdown
from .store import Store, utcnow


def _open(args: argparse.Namespace) -> tuple[Path, Store, Config]:
    data = data_dir(args.data_dir)
    cfg = load_config(args.config_dir, data_override=args.data_dir)
    return data, Store(db_path(data), read_copy=args.command in {"audit", "evaluate"}), cfg


def _split_csv_args(values: list[str] | None) -> list[str]:
    out: list[str] = []
    for v in values or []:
        for part in str(v).split(","):
            s = part.strip()
            if s:
                out.append(s)
    return out


def _resolve_user_id(store: Store, handle_or_id: str) -> tuple[str | None, str | None]:
    uid, handle = identifier(handle_or_id)
    if uid:
        acct = store.get_account(uid)
        return uid, (acct["username"] if acct else None)
    assert handle is not None
    acct = store.account_by_username(handle)
    return (acct["user_id"] if acct else None), handle


def cmd_init(args: argparse.Namespace) -> int:
    data = data_dir(args.data_dir)
    for sub in ("", "raw", "reports", "config"):
        (data / sub).mkdir(parents=True, exist_ok=True)
    for name in ("interests.example.yaml", "policy.example.yaml"):
        src = REPO_CONFIG_DIR / name
        if not src.is_file():
            src = Path.cwd() / "config" / name
        if not src.is_file():
            src = PACKAGED_CONFIG_DIR / name
        dst = data / "config" / name.replace(".example", "")
        if src.is_file() and not dst.exists():
            shutil.copyfile(src, dst)
    with Store(db_path(data)) as store:
        counts = store.table_counts()
    payload = {
        "data_dir": str(data),
        "config_dir": str(data / "config"),
        "tables": counts,
    }
    print(json.dumps(payload, indent=2))
    if not getattr(args, "json", False):
        print(
            "Edit the private copies in",
            data / "config",
            "(auto-discovered from FOLLOWSCORE_DATA_DIR/config/).",
            file=sys.stderr,
        )
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    _, store, _ = _open(args)
    out: dict[str, Any] = {}
    with store:
        if args.raw_dir:
            out["raw_dir"] = ingest_raw_dir(store, args.raw_dir)
        for path in args.following or []:
            sid = ingest_following(store, path, taken_at=args.snapshot_at)
            out.setdefault("snapshots", []).append(sid)
        for path in args.account_posts or []:
            out.setdefault("account_posts", []).append(ingest_account_posts(store, path))
        for path in args.likes or []:
            out.setdefault("likes", []).append(ingest_activity(store, path, "like"))
        for path in args.bookmarks or []:
            out.setdefault("bookmarks", []).append(ingest_activity(store, path, "bookmark"))
        for path in args.posts or []:
            out.setdefault("posts", []).append(ingest_posts(store, path))
        for path in args.dms or []:
            out.setdefault("dms", []).append(ingest_dms(store, path))
        for path in args.readwise_highlights or []:
            out.setdefault("readwise_highlights", []).append(
                ingest_readwise_highlights(store, path)
            )
        for path in args.reader_docs or []:
            out.setdefault("reader_docs", []).append(ingest_reader_docs(store, path))
        for path in args.readwise_dm_saves or []:
            out.setdefault("readwise_dm_saves", []).append(ingest_readwise_dm_saves(store, path))
        for path in args.decisions or []:
            out.setdefault("decisions", []).append(ingest_decisions(store, path))
        for path in args.never_touch or []:
            # Deprecated: explicit never_touch overrides were removed; lists are ignored.
            out.setdefault("never_touch_ignored", []).append(
                {"path": str(path), "note": "deprecated: never_touch lists are ignored"}
            )
        for path in args.known_identity or []:
            out.setdefault("known_identity", []).append(
                ingest_handle_list(store, path, "known_identity")
            )
        if args.live_following is not None:
            set_live_following(store, args.live_following, args.live_fetched_at)
            out["live_following"] = args.live_following
        if out:
            store.invalidate_scores()
        out["tables"] = store.table_counts()
    print(json.dumps(out, indent=2))
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    data, store, cfg = _open(args)
    with store:
        report = audit(store, cfg, observed_only=args.observed_only)
    report["saved_model"] = previous_metrics(data)
    print(json.dumps(report, indent=2))
    return 0


def cmd_rebuild(args: argparse.Namespace) -> int:
    data = data_dir(args.data_dir)
    cfg = load_config(args.config_dir, data_override=args.data_dir)
    result = rebuild(data, cfg, Path(args.out), args.raw_dir)
    print(json.dumps(result, indent=2))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    data, store, cfg = _open(args)
    with store:
        store.conn.execute("BEGIN")
        rows, labels, weights, info = training_rows(store, cfg, observed_only=args.observed_only)
    if info["positives"] < 2 or info["negatives"] < 2:
        msg = {
            "error": "need at least 2 eligible keeps and 2 eligible cuts with dated evidence",
            "cold_start": True,
            "labels": info,
        }
        print(json.dumps(msg, indent=2), file=sys.stderr if not args.json else sys.stdout)
        return 2
    names = model_feature_names(cfg)
    x = np.array([model_vector(f, cfg) for f in rows], dtype=float)
    y = np.array(labels, dtype=float)
    w = np.array(weights, dtype=float)
    l2 = float(args.l2 if args.l2 is not None else cfg.policy_get("model", "l2"))
    folds = int(cfg.policy_get("model", "folds"))
    seed = int(cfg.policy_get("model", "seed"))
    min_per_class = int(cfg.policy_get("model", "min_labels_per_class", default=10))

    def evaluate(variant):
        return validate_variant(x, y, w, names, rows, cfg, variant, l2, folds, seed)

    if args.command == "evaluate":
        print(
            json.dumps(
                {
                    "labels": info,
                    "observed_only": args.observed_only,
                    "judge": judge_metrics(rows, labels),
                    "previous_model": previous_metrics(data),
                    "variants": {v: summary_metrics(evaluate(v)) for v in VARIANTS},
                },
                indent=2,
            )
        )
        return 0
    metrics = evaluate(args.variant)
    model = LogisticModel(
        feature_names=names, l2=l2, variant=args.variant, observed_only=args.observed_only
    ).fit_calibrated(x, y, w, folds=folds, seed=seed)
    model.feature_signature = feature_signature(cfg)
    model.metrics = summary_metrics(metrics)
    warning = activation_warning(model, min_per_class)
    model_path = data / "model.json"
    metrics_path = data / "train_metrics.json"
    if warning and model_path.exists():
        model_path = data / "model.candidate.json"
        metrics_path = data / "train_metrics.candidate.json"
    model.save(model_path)
    if not warning:
        with Store(db_path(data)) as store:
            store.invalidate_scores()
    summary = {
        "model": str(model_path),
        "variant": model.variant,
        "observed_only": model.observed_only,
        "calibration": model.calibration,
        "labels": info,
        "metrics": metrics,
        "cold_start_recommended": bool(warning),
        "activation_warning": warning,
        "metrics_path": str(metrics_path),
        "top_weights": [{"feature": n, "weight": round(v, 4)} for n, v in model.weights()[:10]],
    }
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def _active_model(data: Path, cfg: Config, store: Store) -> tuple[LogisticModel | None, str | None]:
    path = data / "model.json"
    if not path.is_file():
        return None, "model.json is missing"
    try:
        model = LogisticModel.load(path)
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        return None, f"Invalid model.json ({exc})"
    if model.feature_names != model_feature_names(cfg):
        return None, "model.json feature schema differs from current config"
    if model.feature_signature != feature_signature(cfg):
        return None, "model.json feature definitions differ from current config"
    minimum = int(cfg.policy_get("model", "min_labels_per_class"))
    if warning := activation_warning(model, minimum):
        return None, warning
    info = training_rows(store, cfg, observed_only=model.observed_only)[3]
    if min(info["positives"], info["negatives"]) < minimum:
        return None, f"fewer than {minimum} eligible current labels per class"
    return model, None


def _judge_inputs(
    store: Store,
    labels: dict[str, dict[str, Any]],
    features: dict[str, AccountFeatures],
    run_id: str | None,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Check account identity and the judged post excerpts before saving labels."""
    scored = {s["user_id"]: s["features"] for s in store.scores(run_id)} if run_id else {}
    if run_id and (store.run_metadata(run_id) or {}).get("mock"):
        raise ValueError("Mock scores are for reports only. Run 'followscore score' first.")
    exported = store.judge_targets(run_id) if run_id else None
    owners = store.historical_handles()
    accepted = {}
    unresolved = []
    for key, label in labels.items():
        uid, handle = identifier(key)
        if handle:
            uid = owners.get(handle)
        if not uid or uid not in features or (run_id and uid not in scored):
            unresolved.append(key)
            continue
        previous = scored.get(uid, {})
        name = label.get("handle") or label.get("username") or handle
        if (
            name
            and str(name).lstrip("@").lower()
            != (previous.get("username") or features[uid].username).lower()
        ):
            raise ValueError(f"Conflicting judge identity for {key}")
        if label.get("user_id") is not None and str(label["user_id"]) != uid:
            raise ValueError(f"Conflicting judge ID for {key}")
        recent = features[uid].recent_posts
        if len(recent) < MIN_REVIEW_POSTS:
            raise ValueError(f"Insufficient posts to judge {key}. Run needs-posts and rescore.")
        if exported is not None and uid not in exported:
            unresolved.append(key)
            continue
        expected = evidence_id(uid, recent)
        if (
            (previous and previous.get("recent_posts") != recent)
            or (exported is not None and exported[uid] != expected)
            or label.get("evidence_id", expected if exported is None else None) != expected
        ):
            raise ValueError(f"Stale judge evidence for {key}. Rescore and export again.")
        if uid in accepted:
            raise ValueError(f"Multiple judge verdicts for {uid}")
        accepted[uid] = {**label, "user_id": uid, "evidence_id": expected}
    return accepted, unresolved


def cmd_score(args: argparse.Namespace) -> int:
    data, store, cfg = _open(args)
    run_id = args.run_id or datetime.now(UTC).strftime("run-%Y%m%dT%H%M%SZ-") + uuid4().hex[:12]
    with store:
        store.conn.execute("BEGIN IMMEDIATE")
        if Path(run_id).name != run_id or store.has_run(run_id):
            raise ValueError("Choose a new run ID without path separators.")
        model, reason = (None, None) if args.no_model else _active_model(data, cfg, store)
        cold_start = model is None
        if reason and (data / "model.json").is_file():
            print(
                f"Warning: {reason}. Using cold-start mode. Run 'followscore train'.",
                file=sys.stderr,
            )
        feats = build_features(store, cfg)
        # Load previously imported judge labels as baseline, then overlay --judge / --judge-labels.
        saved_labels = store.judge_labels()
        judge_out = {
            uid: label
            for uid, label in saved_labels.items()
            if uid in feats
            and len(feats[uid].recent_posts) >= MIN_REVIEW_POSTS
            and label.get("evidence_id") == evidence_id(uid, feats[uid].recent_posts)
        }
        if args.judge == "mock":
            shots = _judge_examples(store, cfg, set(feats))
            prompt = build_rubric_prompt(
                feats.values(), [g.name for g in cfg.pillars], few_shots=shots
            )
            mock_out = run_judge(MockJudge(), feats.values(), prompt)
            judge_out.update(mock_out)
        elif args.judge_labels:
            parsed = parse_judge_response(Path(args.judge_labels).read_text(encoding="utf-8"))
            accepted, unresolved = _judge_inputs(store, parsed, feats, store.latest_run_id())
            if unresolved:
                raise ValueError("Unresolved judge targets: " + ", ".join(unresolved))
            for uid, lab in accepted.items():
                judge_out[uid] = lab
                store.save_judge_label(uid, run_id, lab, lab.get("reason"))

        probs: dict[str, float | None] = {}
        if model is not None and feats:
            uids = sorted(feats)
            x = np.array([model_vector(feats[u], cfg) for u in uids], dtype=float)
            ps = model.predict_proba(x)
            probs = {u: float(p) for u, p in zip(uids, ps, strict=True)}
        else:
            probs = {u: None for u in feats}

        verdicts = {}
        for uid, f in feats.items():
            v = classify(f, cfg, keep_prob=probs[uid], judge=judge_out.get(uid))
            verdicts[uid] = v
            details = f.to_dict()
            details["needs_posts"] = "needs_posts" in v.flags
            store.save_score(run_id, uid, details, v.keep_prob, v.bucket, v.reason)
        plan = plan_cuts(verdicts, store, cfg, {u: p for u, p in probs.items() if p is not None})
        snapshot = store.latest_snapshot()
        store.save_run(
            run_id,
            {
                "snapshot_id": snapshot["snapshot_id"] if snapshot else None,
                "plan": plan,
                "cold_start": cold_start,
                "metrics": model.metrics if model else None,
                "ask_batch_size": int(cfg.policy_get("buckets", "ask_batch_size")),
                "mock": args.judge == "mock",
            },
        )

    counts: dict[str, int] = {}
    for v in verdicts.values():
        counts[v.bucket] = counts.get(v.bucket, 0) + 1
    out = {
        "run_id": run_id,
        "cold_start": cold_start,
        "scored": len(verdicts),
        "model_variant": model.variant if model else None,
        "calibration": model.calibration["method"] if model else None,
        "mock": args.judge == "mock",
        "judge_labels_used": sum(1 for uid in feats if uid in judge_out),
        "stale_judge_labels": len((saved_labels.keys() & feats.keys()) - judge_out.keys()),
        "buckets": counts,
        "plan": {
            "following_count": plan["following_count"],
            "source": plan["following_count_source"],
            "target_following": plan["target_following"],
            "unresolved": len(plan["unresolved"]),
            "confident_cuts": len(plan["confident_cuts"]),
            "backfill_cuts": len(plan["backfill_cuts"]),
            "projected_following": plan["projected_following"],
        },
    }
    print(json.dumps(out, indent=2))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    data, store, _ = _open(args)
    with store:
        run_id = args.run_id or store.get_meta("latest_report_id") or store.latest_run_id()
        if not run_id:
            print("No scored run found. Run 'followscore score' first.", file=sys.stderr)
            return 2
        if Path(run_id).name != run_id:
            raise ValueError("Invalid run ID.")
        scores = store.scores(run_id)
        metadata = store.run_metadata(run_id) or {}
        if not scores and not metadata:
            raise ValueError("Unknown score run.")
        cold_start = metadata.get("cold_start")
    out_dir = Path(args.out) if args.out else data / "reports"
    md_path = write_markdown(
        render_markdown(
            scores,
            metadata.get("plan"),
            run_id,
            metrics=metadata.get("metrics"),
            ask_batch_size=metadata.get("ask_batch_size", 20),
            mock=metadata.get("mock", False),
            cold_start=cold_start,
        ),
        out_dir / f"{run_id}.md",
    )
    csv_path = write_csv(scores, out_dir / f"{run_id}.csv", mock=metadata.get("mock", False))
    print(
        json.dumps(
            {
                "run_id": run_id,
                "cold_start": cold_start,
                "markdown": str(md_path),
                "mock": metadata.get("mock", False),
                "csv": str(csv_path),
            },
            indent=2,
        )
    )
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    _, store, cfg = _open(args)
    with store:
        count, source = following_count(store)
        _, _, _, info = training_rows(store, cfg)
        tables = store.table_counts()
        run_id = store.latest_run_id()
        current_ids = store.current_following_ids()
        posts_map = store.account_posts_by_user(current_ids)
        with_posts = sum(1 for uid in current_ids if posts_map.get(uid))
    print(
        json.dumps(
            {
                "following_count": count,
                "following_count_source": source,
                "latest_run_id": run_id,
                "current_with_cached_posts": with_posts,
                "tables": tables,
                "training_labels": info,
            },
            indent=2,
        )
    )
    return 0


def cmd_needs_posts(args: argparse.Namespace) -> int:
    _, store, _ = _open(args)
    wanted_buckets = set(_split_csv_args([args.bucket])) if args.bucket else {ASK, LIKELY_CUT}
    min_posts = int(args.min_posts)
    limit = int(args.limit)
    with store:
        run_id = args.run_id or store.latest_run_id()
        if not run_id:
            print("No scored run found. Run 'followscore score' first.", file=sys.stderr)
            return 2
        scores = store.scores(run_id)
        if (store.run_metadata(run_id) or {}).get("mock"):
            raise ValueError("Mock scores are for reports only. Run 'followscore score' first.")
        posts_map = store.account_posts_by_user(s["user_id"] for s in scores)

    candidates: list[dict[str, Any]] = []
    for s in scores:
        if s["bucket"] not in wanted_buckets:
            continue
        uid = s["user_id"]
        cached = sum(1 for p in posts_map.get(uid, []) if p.get("text"))
        if cached >= min_posts:
            continue
        f = s["features"]
        prob = s["keep_prob"]
        reason = f"{cached} cached post(s) (< {min_posts}); {s['bucket']}" + (
            f" (p={prob:.2f})" if prob is not None else " (cold-start)"
        )
        candidates.append(
            {
                "user_id": uid,
                "handle": f.get("username", ""),
                "name": f.get("name", ""),
                "bucket": s["bucket"],
                "keep_prob": round(prob, 4) if prob is not None else None,
                "cached_posts": cached,
                "reason": reason,
            }
        )

    # Prioritize Ask (most uncertain first), then Likely cut (closest to threshold first).
    candidates.sort(
        key=lambda c: (
            0 if c["bucket"] == ASK else 1,
            c["cached_posts"],
            abs((c["keep_prob"] if c["keep_prob"] is not None else 0.5) - 0.5),
            c["handle"],
        )
    )
    total_flagged = len(candidates)
    batch = candidates[:limit]
    payload = {
        "run_id": run_id,
        "buckets": sorted(wanted_buckets),
        "min_posts": min_posts,
        "total_flagged": total_flagged,
        "returned": len(batch),
        "accounts": batch,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"needs-posts ({run_id}): {total_flagged} flagged, showing {len(batch)}")
        for c in batch:
            print(f"  @{c['handle']} ({c['user_id']}) [{c['bucket']}] - {c['reason']}")
    return 0


def _judge_examples(store: Store, cfg: Config, targets: set[str]) -> list[dict[str, Any]]:
    rows = training_rows(store, cfg)[0]
    return select_few_shots({f.user_id: f for f in rows if f.user_id not in targets})


def cmd_review_sample(args: argparse.Namespace) -> int:
    """Uniform sample of unlabelled accounts with no score or prediction shown."""
    _, store, cfg = _open(args)
    if args.limit < 1:
        raise ValueError("Sample size must be positive")
    with store:
        store.conn.execute("BEGIN")
        run_id = store.latest_run_id()
        if not run_id:
            raise ValueError("Run 'followscore score' first.")
        _check_review_run(store, run_id)
        feats = build_features(store, cfg)
        candidates = []
        for row in store.scores(run_id):
            uid = row["user_id"]
            f = feats.get(uid)
            if (
                f is None
                or not valid_user_id(uid)
                or f.decision
                or row["bucket"] == PROTECT
                or f.known_identity
                or f.affinity == "A2"
                or len(f.recent_posts) < MIN_REVIEW_POSTS
                or f.recent_posts != row["features"].get("recent_posts")
            ):
                continue
            candidates.append(
                {
                    "user_id": uid,
                    "handle": f.username,
                    "evidence_id": evidence_id(uid, f.recent_posts),
                    "recent_posts": f.recent_posts,
                    "bio": f.description,
                    "timeline": f.timeline,
                }
            )
    candidates.sort(key=lambda c: c["user_id"])
    random.Random(args.seed).shuffle(candidates)
    print(
        json.dumps(
            {
                "run_id": run_id,
                "population": len(candidates),
                "seed": args.seed,
                "accounts": candidates[: args.limit],
            },
            indent=2,
        )
    )
    return 0


def cmd_judge_export(args: argparse.Namespace) -> int:
    _, store, cfg = _open(args)
    wanted_buckets = set(_split_csv_args([args.bucket])) if args.bucket else {ASK}
    limit = int(args.limit)
    with store:
        store.conn.execute("BEGIN IMMEDIATE")
        run_id = args.run_id or store.latest_run_id()
        if not run_id:
            raise ValueError("No scored run found. Run 'followscore score' first.")
        _check_review_run(store, run_id)
        feats = build_features(store, cfg)
        selected_scores = [
            s
            for s in store.scores(run_id)
            if s["bucket"] in wanted_buckets
            and s["user_id"] in feats
            and len(feats[s["user_id"]].recent_posts) >= MIN_REVIEW_POSTS
        ]
        selected_scores.sort(
            key=lambda s: abs((s["keep_prob"] if s["keep_prob"] is not None else 0.5) - 0.5)
        )
        accounts = []
        for s in selected_scores[:limit]:
            account = feats[s["user_id"]]
            if s["features"].get("recent_posts") != account.recent_posts:
                raise ValueError("Post evidence changed. Run 'followscore score' again.")
            accounts.append(account)
        targets = {a.user_id for a in accounts}
        shots = _judge_examples(store, cfg, targets)
        store.record_judge_export(
            run_id, {a.user_id: evidence_id(a.user_id, a.recent_posts) for a in accounts}
        )

    pillars = [g.name for g in cfg.pillars]
    if args.format == "json":
        text = json.dumps(
            {
                "run_id": run_id,
                "buckets": sorted(wanted_buckets),
                "pillars": pillars,
                "schema": JUDGE_OUTPUT_SCHEMA,
                "few_shots": shots,
                "accounts": [account_summary(a) for a in accounts],
            },
            indent=2,
            ensure_ascii=False,
        )
    else:
        text = build_rubric_prompt(accounts, pillars, few_shots=shots)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
        print(
            json.dumps(
                {"out": str(out_path), "accounts": len(accounts), "format": args.format},
                indent=2,
            )
        )
    else:
        print(text)
    return 0


def cmd_judge_import(args: argparse.Namespace) -> int:
    if not args.path or args.path == "-":
        raw = sys.stdin.read()
    else:
        raw = Path(args.path).read_text(encoding="utf-8")
    parsed = parse_judge_response(raw)
    _, store, cfg = _open(args)
    imported = 0
    unresolved: list[str] = []
    with store:
        store.conn.execute("BEGIN IMMEDIATE")
        run_id = args.run_id or store.latest_run_id()
        accepted, unresolved = _judge_inputs(store, parsed, build_features(store, cfg), run_id)
        run_id = run_id or "imported"
        for uid, lab in accepted.items():
            store.save_judge_label(uid, run_id, lab, lab.get("reason"))
            imported += 1
        if imported:
            store.invalidate_scores()
    print(
        json.dumps(
            {"run_id": run_id, "imported": imported, "unresolved": unresolved},
            indent=2,
        )
    )
    return 0


def cmd_decide(args: argparse.Namespace) -> int:
    wave = args.wave or datetime.now(UTC).strftime("%Y-%m-%d")
    note = args.note

    items: list[tuple[str, str, str | None]] = []
    supplied_evidence = {}
    for h in _split_csv_args(args.keep):
        items.append((h, "keep", note))
    for h in _split_csv_args(args.cut):
        items.append((h, "cut", note))
    ignored_legacy: list[str] = list(_split_csv_args(args.never_touch))
    for h in _split_csv_args(args.known):
        items.append((h, "known_identity", note))

    if args.json_stdin:
        payload = json.loads(sys.stdin.read())
        if isinstance(payload, dict):
            for k, vals in payload.items():
                dec = STATUS_MAP.get(str(k).strip().lower())
                if dec is None:
                    raise ValueError(f"Unknown decision: {k}")
                if dec and isinstance(vals, list):
                    for h in vals:
                        items.append((str(h), dec, note))
        elif isinstance(payload, list):
            for entry in payload:
                if isinstance(entry, dict):
                    name = entry.get("handle") or entry.get("username")
                    h = entry.get("user_id") or (handle_token(name) if name else None)
                    if "user_id" in entry and not valid_user_id(entry["user_id"]):
                        raise ValueError("Expected a numeric user ID for decision")
                    if "evidence_id" in entry:
                        if not entry.get("user_id") or str(h) in supplied_evidence:
                            raise ValueError("Use one numeric user ID per reviewed account")
                        supplied_evidence[str(h)] = entry["evidence_id"]
                    dec = STATUS_MAP.get(str(entry.get("decision")).strip().lower())
                    if not dec:
                        raise ValueError("Unknown or missing decision")
                    if h and dec:
                        items.append((str(h), str(dec), entry.get("note") or note))

    counts: Counter[str] = Counter()
    _, store, cfg = _open(args)
    with store:
        store.conn.execute("BEGIN IMMEDIATE")
        now_iso = utcnow()
        if supplied_evidence:
            current = build_features(store, cfg)
            for uid, expected in supplied_evidence.items():
                f = current.get(uid)
                if (
                    f is None
                    or len(f.recent_posts) < MIN_REVIEW_POSTS
                    or (evidence_id(uid, f.recent_posts) != expected)
                ):
                    raise ValueError("Stale decision evidence. Review the current posts again.")
        kept_items = []
        for item in items:
            if str(item[1]).strip().lower() in {"never_touch", "never-touch", "protected"}:
                ignored_legacy.append(item[0])
                continue
            kept_items.append(item)
        for handle_or_id, decision, item_note in kept_items:
            uid, uname = _resolve_user_id(store, handle_or_id)
            if not uid and not uname:
                continue
            changed = store.add_decision(
                decision,
                user_id=uid,
                username=uname,
                decided_at=now_iso,
                wave=wave,
                note=item_note,
                observed=True,
            )
            if changed:
                counts[decision] += 1
            if decision == "known_identity":
                store.invalidate_scores()
            elif uid and decision in {"keep", "cut", "approved_cut"}:
                store.mark_reviewed(uid)
        store.commit()
    result: dict[str, Any] = {"recorded": dict(counts), "total": sum(counts.values())}
    if ignored_legacy:
        result["ignored_never_touch"] = ignored_legacy
        result["warning"] = (
            "never_touch is deprecated and ignored: protection is signal-driven "
            "(A2 engagement, known_identity, or a high-confidence judge Protect verdict)"
        )
    print(json.dumps(result, indent=2))
    return 0


def _queue_targets(args: argparse.Namespace, store: Store) -> list[str]:
    values = _split_csv_args(getattr(args, "targets", None))
    if getattr(args, "from_file", None):
        values.extend(read_target_file(args.from_file, store))
    seen: set[tuple[str | None, str | None]] = set()
    out: list[str] = []
    for v in values:
        k = identifier(v)
        if k not in seen:
            seen.add(k)
            out.append(v)
    return out


def _emit_queue(
    payload: dict[str, Any], as_json: bool, lines: list[str], *, transaction: Store | None = None
) -> None:
    """Prepare output before committing, and distinguish a failed delivery from rollback."""
    text = json.dumps(payload, indent=2, allow_nan=False) if as_json else "\n".join(lines)
    if transaction is not None:
        transaction.commit()
    try:
        print(text, flush=True)
    except (OSError, ValueError) as exc:
        if transaction is not None:
            raise ValueError(
                "Queue transaction committed but output failed. Check queue list and status "
                "before retrying."
            ) from exc
        raise


def _label(row: dict[str, Any]) -> str:
    if row.get("handle"):
        return "@" + row["handle"]
    return str(row.get("user_id"))


def cmd_queue(args: argparse.Namespace) -> int:
    _, store, cfg = _open(args)
    action = args.queue_command
    as_json = bool(getattr(args, "json", False))
    with store:
        if action in {"add", "next", "done", "remove", "rate-limit"}:
            execution_policy(cfg.policy)
        if action in {"add", "remove"}:
            store.conn.execute("BEGIN IMMEDIATE")
        if action == "add":
            counts: Counter[str] = Counter()
            items = []
            for target in _queue_targets(args, store):
                key, handle = resolve_target(store, target)
                if key is None:
                    continue
                result = store.queue_add(key, handle, note=args.note, approved_by=args.approved_by)
                counts[result] += 1
                items.append({"input": target, "user_id": key, "handle": handle, "result": result})
            payload = {"queued": dict(counts), "total": len(items), "items": items}
            payload["status"] = budget(store, cfg.policy)
            _emit_queue(
                payload,
                as_json,
                [f"{_label(i)}: {i['result']}" for i in items]
                + [f"pending: {payload['status']['pending']}"],
                transaction=store,
            )
            return 0

        if action == "list":
            now = utcnow()
            rows = []
            for item in store.queue_list(args.status):
                row = public_row(item)
                expiry = item["expires_at"]
                row["reserved_until"] = expiry if expiry and expiry > now else None
                row["reservation_id"] = item["reservation_id"]
                rows.append(row)
            payload = {"status": args.status, "count": len(rows), "items": rows}
            _emit_queue(
                payload,
                as_json,
                [
                    f"{_label(r)}\t{r['status']}\t{r['added_at']}\t{r['reservation_id'] or '-'}"
                    for r in rows
                ]
                or [f"no {args.status} queue items"],
            )
            return 0

        if action == "status":
            payload = budget(store, cfg.policy)
            _emit_queue(
                payload,
                as_json,
                [
                    f"pending: {payload['pending']}  done: {payload['done']}",
                    f"reserved: {payload['reserved']}",
                    f"unfollowed last 15m: {payload['unfollowed_last_15m']}"
                    f" / {payload['limits']['max_per_15m']}",
                    f"unfollowed last 60m: {payload['unfollowed_last_60m']}"
                    f" / {payload['limits']['max_per_hour']}",
                    f"allowed_now: {payload['allowed_now']}",
                    f"backoff_active: {payload['backoff_active']}",
                    f"next_available_at: {payload['next_available_at']}",
                ],
            )
            return 0

        if action == "next":
            b, rows, expires_at = reserve_next(store, cfg.policy, args.limit)
            payload = {
                "reserved_until": expires_at,
                "reservation_id": rows[0]["reservation_id"] if rows else None,
                "already_reserved": b["reserved"],
                "accounts": rows,
                "count": len(rows),
                "allowed_now": b["allowed_now"],
                "pending": b["pending"],
                "wait_until": b["next_available_at"] if b["allowed_now"] == 0 else None,
                "throttled_by": b["throttled_by"],
                "min_delay_seconds": b["limits"]["min_delay_seconds"],
                "max_delay_seconds": b["limits"]["max_delay_seconds"],
            }
            lines = [f"{_label(r)} ({r['user_id']})" for r in rows]
            if expires_at:
                lines.append(
                    f"reserved until {expires_at} (reservation ID {payload['reservation_id']})"
                )
            if not rows:
                lines.append(
                    f"nothing to unfollow now (allowed_now={b['allowed_now']}, "
                    f"pending={b['pending']}, wait_until={payload['wait_until']})"
                )
            lines.append(
                f"use a random delay of {payload['min_delay_seconds']}-"
                f"{payload['max_delay_seconds']} seconds between unfollows"
            )
            _emit_queue(payload, as_json, lines, transaction=store)
            return 0

        if action == "done":
            now = utcnow()
            done, missing, not_pending = [], [], []
            for target in _queue_targets(args, store):
                # Lock before resolving a mutable handle. For numeric IDs, mark_done
                # takes the lock and rechecks the reservation immediately before writing.
                handle = identifier(target)[1]
                if handle and not store.conn.in_transaction:
                    store.conn.execute("BEGIN IMMEDIATE")
                key, _ = resolve_target(store, target)
                row = store.queue_by_id(key) if key else None
                if row is None:
                    missing.append(target)
                    continue
                if row["status"] != "pending":
                    not_pending.append({"input": target, "status": row["status"]})
                    continue
                if handle and (
                    args.reservation_id
                    or row["reservation_count"]
                    or (not key.startswith("handle:") and store.historical_owner(handle) != key)
                ):
                    raise ValueError(
                        "Complete reserved or renamed accounts by numeric user ID from queue next."
                    )
                completed = mark_done(
                    store,
                    row,
                    reservation_id=args.reservation_id,
                    record_decision=not args.no_decide,
                    note=args.note,
                    now=now,
                )
                if completed:
                    done.append(completed)
                else:
                    latest = store.queue_by_id(row["user_id"])
                    not_pending.append({"input": target, "status": latest["status"]})
            payload = {
                "done": done,
                "count": len(done),
                "decisions_logged": 0 if args.no_decide else len(done),
                "not_in_queue": missing,
                "not_pending": not_pending,
                "status": budget(store, cfg.policy),
            }
            _emit_queue(
                payload,
                as_json,
                [f"done: {_label(r)}" for r in done]
                + [f"not in queue: {m}" for m in missing]
                + [f"not pending: {m['input']} ({m['status']})" for m in not_pending]
                + [f"allowed_now: {payload['status']['allowed_now']}"],
                transaction=store,
            )
            return 0 if not missing else 1

        if action == "rate-limit":
            now = utcnow()
            store.queue_add_event("rate_limited", occurred_at=now, detail=args.detail)
            payload = {"recorded": "rate_limited", "occurred_at": now}
            payload.update(budget(store, cfg.policy))
            _emit_queue(
                payload,
                as_json,
                [
                    f"rate limit recorded at {now}",
                    f"backoff until: {payload['backoff_until']}",
                ],
                transaction=store,
            )
            return 0

        if action == "remove":
            now = utcnow()
            removed, missing = [], []
            for target in _queue_targets(args, store):
                key, _ = resolve_target(store, target)
                row = store.queue_by_id(key) if key else None
                # A formerly unknown handle can now have an ID. Cancellation
                # by that handle must still reach a held, unresolved approval.
                _, handle = identifier(target)
                if handle and (row is None or row["status"] != "pending"):
                    row = store.queue_by_id("handle:" + handle)
                if row is None or row["status"] != "pending":
                    missing.append(target)
                    continue
                if not store.queue_set_status(row["user_id"], "removed", note=args.note, now=now):
                    missing.append(target)
                    continue
                removed.append(public_row({**row, "status": "removed", "updated_at": now}))
            payload = {
                "removed": removed,
                "count": len(removed),
                "not_pending": missing,
                "status": budget(store, cfg.policy),
            }
            _emit_queue(
                payload,
                as_json,
                [f"removed: {_label(r)}" for r in removed] + [f"not pending: {m}" for m in missing],
                transaction=store,
            )
            return 0 if not missing else 1

    print(f"unknown queue command: {action}", file=sys.stderr)
    return 2


def _check_review_run(store: Store, run_id: str) -> None:
    if store.get_meta("scores_stale") == "1" and run_id == store.latest_run_id():
        raise ValueError("Scores are out of date. Run 'followscore score' first.")
    metadata = store.run_metadata(run_id)
    if not metadata or "schema_version" not in metadata:
        if not store.has_run(run_id):
            raise ValueError(f"Unknown score run: {run_id}")
        raise ValueError("Legacy scores require a fresh score before review.")
    if metadata.get("mock"):
        raise ValueError("Mock scores are for reports only. Run 'followscore score' first.")


def cmd_next_batch(args: argparse.Namespace) -> int:
    _, store, _ = _open(args)
    wanted = _split_csv_args([args.buckets]) if args.buckets else [LIKELY_CUT, ASK]
    limit = int(args.limit)
    with store:
        run_id = args.run_id or store.latest_run_id()
        if not run_id:
            print("No scored run found. Run 'followscore score' first.", file=sys.stderr)
            return 2
        _check_review_run(store, run_id)
        reviewed = set() if args.include_reviewed else store.reviewed_ids(run_id)
        scores = [row for row in store.scores(run_id) if row["user_id"] not in reviewed]

    ordered: list[dict[str, Any]] = []
    for bucket in wanted:
        sub = [s for s in scores if s["bucket"] == bucket]
        if bucket == ASK:
            sub.sort(
                key=lambda s: abs((s["keep_prob"] if s["keep_prob"] is not None else 0.5) - 0.5)
            )
        else:
            sub = sort_scores(sub)
        ordered.extend(sub)

    # Unresolved accounts remain visible for lookup, after evidence-backed rows.
    ordered.sort(key=lambda s: s["features"].get("needs_posts", False))
    batch = []
    for s in ordered[:limit]:
        f = s["features"]
        pillars = f.get("pillars", {})
        top = [k for k, v in sorted(pillars.items(), key=lambda kv: -kv[1]) if v > 0][:3]
        batch.append(
            {
                "bucket": s["bucket"],
                "handle": f.get("username", ""),
                "user_id": s["user_id"],
                "name": f.get("name", ""),
                "keep_prob": round(s["keep_prob"], 4) if s["keep_prob"] is not None else None,
                "affinity": f.get("affinity", "A0"),
                "readwise_saves": f.get("readwise_saves", 0),
                "cached_posts": f.get("cached_post_count", 0),
                "needs_posts": f.get("needs_posts", False),
                "top_pillars": top,
                "protected": bool(f.get("protected", False)),
                "reason": s["reason"],
                "recent_posts": (f.get("recent_posts") or [])[:2],
            }
        )
    payload = {"run_id": run_id, "returned": len(batch), "accounts": batch}
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"next-batch ({run_id}): {len(batch)} accounts")
        for a in batch:
            prob = f"{a['keep_prob']:.2f}" if a["keep_prob"] is not None else "n/a"
            label = "Unresolved" if a["needs_posts"] else a["bucket"]
            print(
                f"  [{label}] @{a['handle']} (p={prob}, {a['affinity']}, "
                f"posts={a['cached_posts']}) - {a['reason']}"
            )
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    data, store, cfg = _open(args)
    now = datetime.now(UTC)
    min_per_class = int(cfg.policy_get("model", "min_labels_per_class", default=10))
    warnings: list[str] = []

    using_example_config = bool(cfg.example_files)
    if using_example_config:
        warnings.append(
            f"Using generic defaults for {', '.join(cfg.example_files)}. "
            f"Check private configuration in {cfg.resolved_config_dir or data / 'config'}."
        )

    with store:
        snap = store.latest_snapshot()
        count, source = following_count(store)
        current_ids = store.current_following_ids()
        with_bio = 0
        for uid in current_ids:
            prof = store.historical_profile(uid)
            if (prof.get("description") or "").strip():
                with_bio += 1
        posts_map = store.account_posts_by_user(current_ids)
        with_posts = sum(1 for uid in current_ids if posts_map.get(uid))
        total_posts = store.table_counts()["account_posts"]
        _, _, _, label_info = training_rows(store, cfg)
        model, model_warning = _active_model(data, cfg, store)
        run_id = store.latest_run_id()

    snap_at = snap["taken_at"] if snap else None
    snap_age_days = None
    snap_stale = False
    if snap_at:
        dt = parse_time(snap_at)
        if dt is not None:
            snap_age_days = round(max(0.0, (now - dt).total_seconds() / 86400.0), 1)
            snap_stale = snap_age_days > 14.0
    else:
        warnings.append("No following snapshot ingested yet.")
    if snap_stale:
        warnings.append(f"Latest following snapshot is {snap_age_days} days old (> 14 days).")

    total_current = len(current_ids)
    bio_pct = round(100.0 * with_bio / total_current, 1) if total_current else 0.0
    post_pct = round(100.0 * with_posts / total_current, 1) if total_current else 0.0
    if total_current and post_pct < 25.0:
        warnings.append(
            f"Only {with_posts}/{total_current} ({post_pct}%) current follows have cached posts. "
            "Run 'followscore needs-posts' and ingest recent posts for uncertain accounts."
        )

    ready_to_train = min(label_info["positives"], label_info["negatives"]) >= min_per_class
    cold_start = model is None
    if not ready_to_train:
        warnings.append(
            f"Cold-start mode: {label_info['positives']} keep / {label_info['negatives']} cut "
            f"labels (< {min_per_class} per class). 'followscore score' works in heuristic+judge "
            "mode until you log more decisions."
        )
    if label_info["missing_evidence"]:
        warnings.append(
            "Some decisions have no frozen evidence. Run 'followscore audit' and use "
            "'followscore rebuild --out' to reconstruct dated history in a separate directory."
        )

    model_exists = (data / "model.json").is_file()
    if ready_to_train and model_warning:
        warnings.append(f"{model_warning}. Review 'followscore evaluate' before retraining.")

    report = {
        "version": __version__,
        "data_dir": str(data),
        "db_path": str(db_path(data)),
        "config": {
            "resolved_config_dir": (
                str(cfg.resolved_config_dir) if cfg.resolved_config_dir else None
            ),
            "interests_path": str(cfg.interests_path) if cfg.interests_path else None,
            "policy_path": str(cfg.policy_path) if cfg.policy_path else None,
            "using_example_config": using_example_config,
            "example_files": cfg.example_files,
        },
        "following": {
            "count": count,
            "source": source,
            "latest_snapshot_at": snap_at,
            "snapshot_age_days": snap_age_days,
            "snapshot_stale": snap_stale,
        },
        "coverage": {
            "with_bio": with_bio,
            "total": total_current,
            "bio_pct": bio_pct,
            "accounts_with_posts": with_posts,
            "total_cached_posts": total_posts,
            "post_pct": post_pct,
        },
        "labels": label_info,
        "min_labels_per_class": min_per_class,
        "cold_start": cold_start,
        "model_exists": model_exists,
        "ready_to_train": ready_to_train,
        "latest_run_id": run_id,
        "warnings": warnings,
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"followscore doctor v{__version__}")
        print(f"  data_dir:  {data}")
        print(f"  config:    {report['config']['resolved_config_dir'] or '(example defaults)'}")
        print(f"  following: {count} ({source}, snapshot age: {snap_age_days}d)")
        print(
            f"  coverage:  bios {with_bio}/{total_current} ({bio_pct}%), "
            f"posts {with_posts}/{total_current} ({post_pct}%)"
        )
        print(
            f"  labels:    {label_info['positives']} keep / {label_info['negatives']} cut "
            f"(cold_start={cold_start})"
        )
        if warnings:
            print("  warnings:")
            for w in warnings:
                print(f"    - {w}")
        else:
            print("  status:    healthy")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="followscore", description="Post-first X following triage")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--data-dir", help="private data directory (default: $FOLLOWSCORE_DATA_DIR)")
    p.add_argument(
        "--config-dir",
        help=(
            "private config directory "
            "(default: $FOLLOWSCORE_CONFIG_DIR or $FOLLOWSCORE_DATA_DIR/config)"
        ),
    )
    sub = p.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="create private data directory and example config copies")
    init.add_argument("--json", action="store_true", help="JSON output only")

    ing = sub.add_parser("ingest", help="ingest X / Readwise exports into SQLite")
    ing.add_argument("--raw-dir", help="auto-detect and ingest raw export files from a directory")
    ing.add_argument("--following", action="append", help="following snapshot JSON / JSONL")
    ing.add_argument("--snapshot-at", help="ISO timestamp for --following snapshot")
    ing.add_argument(
        "--account-posts", action="append", help="authored/observed posts per account JSON / JSONL"
    )
    ing.add_argument("--likes", action="append")
    ing.add_argument("--bookmarks", action="append")
    ing.add_argument("--posts", action="append", help="your own posts")
    ing.add_argument("--dms", action="append", help="DM interaction records (no content)")
    ing.add_argument("--readwise-highlights", action="append")
    ing.add_argument("--reader-docs", action="append")
    ing.add_argument("--readwise-dm-saves", action="append")
    ing.add_argument("--decisions", action="append", help="decision log CSV")
    ing.add_argument(
        "--never-touch",
        action="append",
        help="deprecated and ignored: explicit never_touch overrides were removed",
    )
    ing.add_argument("--known-identity", action="append", help="list of known-identity handles")
    ing.add_argument("--live-following", type=int, help="freshly fetched live following count")
    ing.add_argument("--live-fetched-at")
    ing.add_argument("--json", action="store_true", help="structured JSON output")

    audit_parser = sub.add_parser("audit", help="inspect training evidence on a read-only copy")
    candidate = sub.add_parser("rebuild", help="reconstruct a private candidate in a new directory")
    candidate.add_argument(
        "--out", required=True, help="new private directory outside the repository"
    )
    candidate.add_argument("--raw-dir", help="optional archived exports to ingest in the copy")
    tr = sub.add_parser("train", help="fit and save a calibrated logistic model")
    tr.add_argument("--variant", choices=VARIANTS, default="full")
    ev = sub.add_parser("evaluate", help="compare model variants without replacing the saved model")
    for parser in (tr, ev):
        parser.add_argument("--l2", type=float)
    for parser in (tr, ev, audit_parser):
        parser.add_argument(
            "--observed-only", action="store_true", help="exclude reconstructed historical evidence"
        )
    for parser in (tr, ev, audit_parser, candidate):
        parser.add_argument("--json", action="store_true", help="structured JSON output")

    sc = sub.add_parser("score", help="score current follows into buckets (supports cold-start)")
    sc.add_argument("--run-id")
    sc.add_argument("--no-model", action="store_true", help="force cold-start heuristic/judge mode")
    sc.add_argument("--judge", choices=["mock"], help="run the offline mock judge")
    sc.add_argument("--judge-labels", help="JSON of judge labels keyed by handle or user id")
    sc.add_argument("--json", action="store_true", help="structured JSON output")

    rp = sub.add_parser("report", help="write Markdown and CSV triage reports")
    rp.add_argument("--run-id")
    rp.add_argument("--out")
    rp.add_argument("--json", action="store_true", help="structured JSON output")

    st = sub.add_parser("stats", help="show store and label statistics")
    st.add_argument("--json", action="store_true", help="structured JSON output")
    sample = sub.add_parser("review-sample", help="sample eligible accounts without predictions")
    sample.add_argument("--limit", type=int, default=20)
    sample.add_argument("--seed", type=int, default=7)
    sample.add_argument("--json", action="store_true", help="structured JSON output")

    np_cmd = sub.add_parser(
        "needs-posts", help="list uncertain/cut accounts with too few cached posts"
    )
    np_cmd.add_argument("--bucket", default="Ask,Likely cut", help="comma-separated buckets")
    np_cmd.add_argument("--limit", type=int, default=50)
    np_cmd.add_argument("--min-posts", type=int, default=MIN_REVIEW_POSTS)
    np_cmd.add_argument("--run-id")
    np_cmd.add_argument("--json", action="store_true", help="structured JSON output")

    je = sub.add_parser(
        "judge-export", help="export rubric prompt or JSON batch for in-session agent judging"
    )
    je.add_argument("--bucket", default="Ask", help="comma-separated buckets to export")
    je.add_argument("--limit", type=int, default=30)
    je.add_argument("--format", choices=["prompt", "json"], default="prompt")
    je.add_argument("--out", help="write output to file instead of stdout")
    je.add_argument("--run-id")

    ji = sub.add_parser("judge-import", help="import structured judge labels from file or stdin")
    ji.add_argument("path", nargs="?", default="-", help="JSON file path or '-' for stdin")
    ji.add_argument("--run-id")
    ji.add_argument("--json", action="store_true", help="structured JSON output")

    dc = sub.add_parser("decide", help="record keep/cut training labels and known identities")
    dc.add_argument("--keep", action="append", help="comma-separated handles/ids to keep")
    dc.add_argument("--cut", action="append", help="comma-separated handles/ids to cut")
    dc.add_argument(
        "--never-touch",
        action="append",
        help="deprecated and ignored (explicit overrides were removed)",
    )
    dc.add_argument(
        "--known", action="append", help="comma-separated handles/ids of known identities"
    )
    dc.add_argument("--note", help="optional note attached to these decisions")
    dc.add_argument("--wave", help="optional wave label (default: today's UTC date)")
    dc.add_argument("--json-stdin", action="store_true", help="read JSON decisions from stdin")
    dc.add_argument("--json", action="store_true", help="structured JSON output")

    nb = sub.add_parser("next-batch", help="return the next actionable triage batch")
    nb.add_argument("--limit", type=int, default=20)
    nb.add_argument("--buckets", default="Likely cut,Ask", help="comma-separated buckets in order")
    nb.add_argument("--run-id")
    nb.add_argument(
        "--include-reviewed", action="store_true", help="include earlier decisions from this run"
    )
    nb.add_argument("--json", action="store_true", help="structured JSON output")

    dr = sub.add_parser("doctor", help="preflight check of config, snapshots, coverage and model")
    dr.add_argument("--json", action="store_true", help="structured JSON output")

    q = sub.add_parser(
        "queue", help="offline unfollow queue and rolling rate-limit log (no X access)"
    )
    qsub = q.add_subparsers(dest="queue_command", required=True)
    qa = qsub.add_parser("add", help="enqueue explicitly user-approved unfollows")
    qa.add_argument("targets", nargs="*", help="handles or user ids (comma-separated ok)")
    qa.add_argument("--from-file", help="txt (one per line) or CSV of handles/ids")
    qa.add_argument("--note", help="optional note")
    qa.add_argument("--approved-by", help="optional label for who approved the batch")
    qa.add_argument("--json", action="store_true", help="structured JSON output")
    ql = qsub.add_parser("list", help="list queued accounts")
    ql.add_argument(
        "--status", choices=["pending", "done", "skipped", "removed", "all"], default="pending"
    )
    ql.add_argument("--json", action="store_true", help="structured JSON output")
    qs = qsub.add_parser("status", help="show queue counts and the current rate-limit budget")
    qs.add_argument("--json", action="store_true", help="structured JSON output")
    qn = qsub.add_parser("next", help="pending accounts that may be unfollowed right now")
    qn.add_argument("--limit", type=int, help="maximum accounts to return")
    qn.add_argument("--json", action="store_true", help="structured JSON output")
    qd = qsub.add_parser("done", help="mark confirmed unfollows done and log the log event")
    qd.add_argument("targets", nargs="+", help="numeric user IDs returned by queue next")
    qd.add_argument(
        "--no-decide", action="store_true", help="do not record a cut decision for these accounts"
    )
    qd.add_argument("--note", help="optional note")
    qd.add_argument("--reservation-id", help="batch ID from queue next, required after reissue")
    qd.add_argument("--json", action="store_true", help="structured JSON output")
    qr = qsub.add_parser(
        "rate-limit", help="record that X rate-limited or errored; starts the backoff cooldown"
    )
    qr.add_argument("--detail", help="what X showed (toast, error, challenge)")
    qr.add_argument("--json", action="store_true", help="structured JSON output")
    qrm = qsub.add_parser("remove", help="cancel pending queue items")
    qrm.add_argument("targets", nargs="+", help="handles or user ids")
    qrm.add_argument("--note", help="optional note")
    qrm.add_argument("--json", action="store_true", help="structured JSON output")

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {
        "init": cmd_init,
        "ingest": cmd_ingest,
        "audit": cmd_audit,
        "rebuild": cmd_rebuild,
        "evaluate": cmd_train,
        "train": cmd_train,
        "score": cmd_score,
        "report": cmd_report,
        "stats": cmd_stats,
        "review-sample": cmd_review_sample,
        "needs-posts": cmd_needs_posts,
        "judge-export": cmd_judge_export,
        "judge-import": cmd_judge_import,
        "decide": cmd_decide,
        "next-batch": cmd_next_batch,
        "doctor": cmd_doctor,
        "queue": cmd_queue,
    }
    try:
        return handlers[args.command](args)
    except (ValueError, csv.Error) as exc:
        print(f"followscore: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
