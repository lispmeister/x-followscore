"""``followscore`` command-line interface.

Commands: ``init``, ``ingest``, ``train``, ``score``, ``report``, ``stats``.
All private data is read from and written to ``FOLLOWSCORE_DATA_DIR`` (or
``--data-dir``); private config comes from ``FOLLOWSCORE_CONFIG_DIR``.
The CLI only reads exported files and never contacts X or Readwise.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .config import REPO_CONFIG_DIR, Config, data_dir, db_path, load_config
from .features import build_features, model_feature_names, model_vector, training_rows
from .ingest import (
    ingest_activity,
    ingest_decisions,
    ingest_dms,
    ingest_following,
    ingest_handle_list,
    ingest_posts,
    ingest_reader_docs,
    ingest_readwise_dm_saves,
    ingest_readwise_highlights,
    set_live_following,
)
from .judge import MockJudge, build_rubric_prompt, run_judge, select_few_shots
from .model import LogisticModel, cross_validate
from .policy import classify, following_count, plan_cuts
from .report import render_markdown, write_csv, write_markdown
from .store import Store, utcnow


def _open(args: argparse.Namespace) -> tuple[Path, Store, Config]:
    data = data_dir(args.data_dir)
    data.mkdir(parents=True, exist_ok=True)
    store = Store(db_path(data))
    cfg = load_config(args.config_dir)
    return data, store, cfg


def cmd_init(args: argparse.Namespace) -> int:
    data = data_dir(args.data_dir)
    for sub in ("", "raw", "reports", "config"):
        (data / sub).mkdir(parents=True, exist_ok=True)
    for name in ("interests.example.yaml", "policy.example.yaml"):
        src = REPO_CONFIG_DIR / name
        if not src.is_file():
            src = Path.cwd() / "config" / name
        if not src.is_file():
            src = Path(__file__).resolve().parent / "examples" / name
        dst = data / "config" / name.replace(".example", "")
        if src.is_file() and not dst.exists():
            shutil.copyfile(src, dst)
    with Store(db_path(data)) as store:
        counts = store.table_counts()
    print(json.dumps({"data_dir": str(data), "tables": counts}, indent=2))
    print("Edit the private copies in", data / "config", "and point FOLLOWSCORE_CONFIG_DIR there.")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    _, store, _ = _open(args)
    out: dict[str, Any] = {}
    with store:
        for path in args.following or []:
            sid = ingest_following(store, path, taken_at=args.snapshot_at)
            out.setdefault("snapshots", []).append(sid)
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
            out.setdefault("never_touch", []).append(ingest_handle_list(store, path, "never_touch"))
        for path in args.known_identity or []:
            out.setdefault("known_identity", []).append(
                ingest_handle_list(store, path, "known_identity")
            )
        if args.live_following is not None:
            set_live_following(store, args.live_following, args.live_fetched_at)
            out["live_following"] = args.live_following
        out["tables"] = store.table_counts()
    print(json.dumps(out, indent=2))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    data, store, cfg = _open(args)
    with store:
        rows, labels, weights, info = training_rows(store, cfg)
        if info["positives"] == 0 or info["negatives"] == 0:
            print("Need both keep and cut decisions to train.", file=sys.stderr)
            return 2
        names = model_feature_names(cfg)
        x = np.asarray([model_vector(f, cfg) for f in rows], dtype=float)
        y = np.asarray(labels, dtype=int)
        w = np.asarray(weights, dtype=float)
        l2 = float(args.l2 if args.l2 is not None else cfg.policy_get("model", "l2"))
        cv = cross_validate(
            x,
            y,
            names,
            w,
            l2=l2,
            folds=int(cfg.policy_get("model", "folds")),
            seed=int(cfg.policy_get("model", "seed")),
        )
        model = LogisticModel(names, l2=l2).fit(x, y, w)
        model.save(data / "model.json")
        cv_public = {k: v for k, v in cv.items() if k != "oof"}
        summary = {
            "trained_at": utcnow(),
            "labels": info,
            "cv": cv_public,
            "weights": model.weights(),
            "intercept": model.intercept_,
        }
        (data / "train_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        store.set_meta("model_trained_at", summary["trained_at"])
    print(json.dumps(summary, indent=2))
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    data, store, cfg = _open(args)
    with store:
        feats = build_features(store, cfg)
        model_path = data / "model.json"
        probs: dict[str, float] = {}
        if model_path.is_file() and not args.no_model:
            model = LogisticModel.load(model_path)
            names = model_feature_names(cfg)
            if model.feature_names == names and feats:
                ids = list(feats)
                x = np.asarray([model_vector(feats[i], cfg) for i in ids], dtype=float)
                probs = dict(zip(ids, (float(p) for p in model.predict_proba(x)), strict=True))
            else:
                print("Model features differ from config; scoring without model.", file=sys.stderr)
        judge_out: dict[str, dict[str, Any]] = {}
        if args.judge == "mock":
            prompt = build_rubric_prompt(
                feats.values(),
                [g.name for g in cfg.pillars],
                select_few_shots(build_features(store, cfg, account_ids=store.ever_followed_ids())),
            )
            judge_out = run_judge(MockJudge(), feats.values(), prompt)
        elif args.judge_labels:
            raw = json.loads(Path(args.judge_labels).read_text(encoding="utf-8"))
            by_handle = {f.username.lower(): uid for uid, f in feats.items()}
            for key, labels in raw.items():
                uid = key if key in feats else by_handle.get(key.lstrip("@").lower())
                if uid:
                    judge_out[uid] = labels
        run_id = args.run_id or datetime.now(UTC).strftime("run-%Y%m%dT%H%M%SZ")
        verdicts = {}
        for uid, f in feats.items():
            v = classify(f, cfg, probs.get(uid), judge_out.get(uid))
            verdicts[uid] = v
            if uid in judge_out:
                store.save_judge_label(uid, run_id, judge_out[uid], judge_out[uid].get("reason"))
            store.save_score(run_id, uid, f.to_dict(), v.keep_prob, v.bucket, v.reason)
        plan = plan_cuts(verdicts, store, cfg, probs)
        store.set_meta("latest_run_id", run_id)
        store.set_meta(f"plan:{run_id}", json.dumps(plan))
        buckets: dict[str, int] = {}
        for v in verdicts.values():
            buckets[v.bucket] = buckets.get(v.bucket, 0) + 1
    print(
        json.dumps(
            {
                "run_id": run_id,
                "buckets": buckets,
                "plan": {k: (len(v) if isinstance(v, list) else v) for k, v in plan.items()},
            },
            indent=2,
        )
    )
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    data, store, cfg = _open(args)
    with store:
        run_id = args.run_id or store.latest_run_id()
        if not run_id:
            print("No scoring run found; run `followscore score` first.", file=sys.stderr)
            return 2
        scores = store.scores(run_id)
        plan = json.loads(store.get_meta(f"plan:{run_id}") or "{}") or {
            "following_count": following_count(store)[0],
            "following_count_source": following_count(store)[1],
            "target_following": None,
            "projected_following": following_count(store)[0],
        }
    metrics = None
    mpath = data / "train_metrics.json"
    if mpath.is_file():
        metrics = json.loads(mpath.read_text(encoding="utf-8")).get("cv")
    out_dir = Path(args.out) if args.out else data / "reports"
    md = render_markdown(
        scores, plan, run_id, metrics, int(cfg.policy_get("buckets", "ask_batch_size"))
    )
    md_path = write_markdown(md, out_dir / f"{run_id}.md")
    csv_path = write_csv(scores, out_dir / f"{run_id}.csv")
    print(json.dumps({"markdown": str(md_path), "csv": str(csv_path)}, indent=2))
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    data, store, cfg = _open(args)
    with store:
        count, source = following_count(store)
        rows, _, _, info = training_rows(store, cfg)
        out = {
            "data_dir": str(data),
            "config_sources": cfg.sources,
            "tables": store.table_counts(),
            "following_count": count,
            "following_count_source": source,
            "training_labels": info,
            "latest_run_id": store.latest_run_id(),
        }
    print(json.dumps(out, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="followscore", description=__doc__.splitlines()[0])
    p.add_argument("--version", action="version", version=f"followscore {__version__}")
    p.add_argument("--data-dir", help="private data dir (default: $FOLLOWSCORE_DATA_DIR)")
    p.add_argument("--config-dir", help="private config dir (default: $FOLLOWSCORE_CONFIG_DIR)")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="create the private data dir, store and config copies")

    ing = sub.add_parser("ingest", help="ingest exported snapshots, activity and decisions")
    ing.add_argument("--following", action="append", help="following snapshot (.jsonl/.json)")
    ing.add_argument("--snapshot-at", help="timestamp of the following snapshot")
    ing.add_argument("--likes", action="append")
    ing.add_argument("--bookmarks", action="append")
    ing.add_argument("--posts", action="append", help="your own posts")
    ing.add_argument("--dms", action="append", help="DM interaction records (no content)")
    ing.add_argument("--readwise-highlights", action="append")
    ing.add_argument("--reader-docs", action="append")
    ing.add_argument("--readwise-dm-saves", action="append")
    ing.add_argument("--decisions", action="append", help="decision log CSV")
    ing.add_argument("--never-touch", action="append", help="list of handles never to suggest")
    ing.add_argument("--known-identity", action="append", help="list of known-identity handles")
    ing.add_argument("--live-following", type=int, help="freshly fetched live following count")
    ing.add_argument("--live-fetched-at")

    tr = sub.add_parser("train", help="train the standardized logistic model")
    tr.add_argument("--l2", type=float)

    sc = sub.add_parser("score", help="score current follows into buckets")
    sc.add_argument("--run-id")
    sc.add_argument("--no-model", action="store_true")
    sc.add_argument("--judge", choices=["mock"], help="run the offline mock judge")
    sc.add_argument("--judge-labels", help="JSON of judge labels keyed by handle or user id")

    rp = sub.add_parser("report", help="write Markdown and CSV triage reports")
    rp.add_argument("--run-id")
    rp.add_argument("--out")

    sub.add_parser("stats", help="show store and label statistics")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {
        "init": cmd_init,
        "ingest": cmd_ingest,
        "train": cmd_train,
        "score": cmd_score,
        "report": cmd_report,
        "stats": cmd_stats,
    }
    return handlers[args.command](args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
