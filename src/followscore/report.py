"""Markdown and CSV triage reports."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any

from .policy import ASK, BUCKET_ORDER, LIKELY_CUT, LIKELY_KEEP, PROTECT

CSV_COLUMNS = [
    "bucket",
    "handle",
    "user_id",
    "name",
    "keep_prob",
    "affinity",
    "readwise_saves",
    "cached_posts",
    "needs_posts",
    "mock",
    "archetype",
    "top_pillars",
    "followers",
    "feed_cost",
    "protected",
    "reason",
]


def _row(score: dict[str, Any]) -> dict[str, Any]:
    f = score["features"]
    pillars = f.get("pillars", {})
    top = [k for k, v in sorted(pillars.items(), key=lambda kv: -kv[1]) if v > 0][:3]
    return {
        "bucket": score["bucket"],
        "handle": f.get("username", ""),
        "user_id": score["user_id"],
        "name": f.get("name", ""),
        "keep_prob": "" if score["keep_prob"] is None else f"{score['keep_prob']:.3f}",
        "affinity": f.get("affinity", ""),
        "readwise_saves": f.get("readwise_saves", 0),
        "cached_posts": f.get("cached_post_count", 0),
        "needs_posts": f.get("needs_posts", False),
        "archetype": f.get("archetype", ""),
        "top_pillars": " ".join(top),
        "followers": f.get("followers", 0),
        "feed_cost": f.get("feed_cost", ""),
        "protected": bool(f.get("protected", False)),
        "reason": score["reason"],
    }


def sort_scores(scores: list[dict[str, Any]]) -> list[dict[str, Any]]:
    order = {b: i for i, b in enumerate(BUCKET_ORDER)}
    return sorted(
        scores,
        key=lambda s: (
            order.get(s["bucket"], 9),
            s["keep_prob"] if s["keep_prob"] is not None else 0.5,
        ),
    )


def write_csv(scores: list[dict[str, Any]], path: str | Path, *, mock: bool = False) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for s in sort_scores(scores):
            w.writerow({**_row(s), "mock": mock})
    return p


def _md_escape(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def render_markdown(
    scores: list[dict[str, Any]],
    plan: dict[str, Any] | None,
    run_id: str,
    metrics: dict[str, Any] | None = None,
    ask_batch_size: int = 20,
    cold_start: bool | None = False,
    mock: bool = False,
) -> str:
    counts = Counter(s["bucket"] for s in scores)
    lines = [
        f"# followscore triage report ({run_id})",
        "",
        "Suggestions only: nothing here changes who you follow.",
        "",
    ]
    if mock:
        lines.append("**Test run with mock judge labels.**")
    if plan is None:
        lines.append("Historical counts, mode and model metrics are unavailable for this run.")
    else:
        following = plan["following_count"]
        projected = plan["projected_following"]
        lines.append(f"- Following: **{following}** (source: {plan['following_count_source']})")
        if plan.get("target_following") is not None:
            lines.append(f"- Target: {plan['target_following']}")
        lines.append(
            f"- Projected after suggested cuts: {following - projected} fewer accounts "
            f"({projected} remaining)"
        )
    if cold_start:
        lines.append(
            "- Mode: **cold-start** (heuristics + affinity + judge; log keep/cut decisions "
            "with `followscore decide` to train the learned model)"
        )
    lines += ["", "| Bucket | Accounts |", "|---|---|"]
    for b in BUCKET_ORDER:
        lines.append(f"| {b} | {counts.get(b, 0)} |")
    if metrics and not cold_start:
        lines += ["", "## Model (cross-validated)", ""]
        for k in (
            "n",
            "positives",
            "negatives",
            "folds",
            "oof_auc",
            "oof_brier",
            "raw_brier",
            "baseline_brier",
        ):
            if k not in metrics:
                continue
            v = metrics.get(k)
            if isinstance(v, float):
                v = f"{v:.3f}"
            lines.append(f"- {k}: {v}")
        if historical := metrics.get("chronological"):
            if historical["tested"]:
                lines.append(
                    f"- Chronological validation covered {historical['tested']} decisions. "
                    f"Brier score {historical['oof_brier']:.3f}, "
                    f"baseline {historical['baseline_brier']:.3f}."
                )
            else:
                lines.append("- Chronological validation needs more dated decision history.")

    def table(title: str, rows: list[dict[str, Any]]) -> None:
        lines.extend(["", f"## {title} ({len(rows)})", ""])
        if not rows:
            lines.append("_none_")
            return
        lines.append(
            "| Handle | P(keep) | Affinity | Saves | Posts | Archetype | Pillars | Reason |"
        )
        lines.append("|---|---|---|---|---|---|---|---|")
        for s in rows:
            r = _row(s)
            lines.append(
                "| @"
                + " | ".join(
                    _md_escape(r[c])
                    for c in (
                        "handle",
                        "keep_prob",
                        "affinity",
                        "readwise_saves",
                        "cached_posts",
                        "archetype",
                        "top_pillars",
                        "reason",
                    )
                )
                + " |"
            )

    unresolved = [s for s in scores if s["features"].get("needs_posts")]
    ordered = sort_scores([s for s in scores if not s["features"].get("needs_posts")])
    cuts = [s for s in ordered if s["bucket"] == LIKELY_CUT]
    table("Likely cut", cuts)
    if unresolved:
        table("Unresolved pending post lookup", unresolved)
    ask = [s for s in ordered if s["bucket"] == ASK]
    ask.sort(key=lambda s: abs((s["keep_prob"] if s["keep_prob"] is not None else 0.5) - 0.5))
    table(f"Ask: {min(len(ask), ask_batch_size)} most uncertain", ask[:ask_batch_size])
    table("Likely keep", [s for s in ordered if s["bucket"] == LIKELY_KEEP])
    lines += [
        "",
        f"## Protect ({counts.get(PROTECT, 0)})",
        "",
        "Protected accounts are never suggested.",
    ]
    return "\n".join(lines) + "\n"


def write_markdown(text: str, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p
