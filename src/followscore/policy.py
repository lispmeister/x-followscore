"""Map four-axis signals, model probability and judge output to buckets.

There are no explicit hard overrides. Protect is driven only by signals:
behavioral strong affinity (A2), an explicitly flagged known_identity, or a
high-confidence Protect verdict from the judge. Logged keep / cut decisions are
training labels and judge few-shot examples only, and legacy never_touch rows
are ignored.

Buckets: Protect, Likely keep, Ask, Likely cut.

The live following count comes from the latest snapshot (or a freshly recorded
live count), never from a stale side file, so cut backfill cannot be triggered
by an outdated number.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import Config
from .features import AccountFeatures, strong_kinds_from_config
from .ingest import parse_time
from .store import Store

PROTECT = "Protect"
LIKELY_KEEP = "Likely keep"
ASK = "Ask"
LIKELY_CUT = "Likely cut"
BUCKET_ORDER = [PROTECT, LIKELY_KEEP, ASK, LIKELY_CUT]

BUILDER_ARCHETYPES = {"builder_researcher", "founder_operator", "domain_analyst"}
NOISE_ARCHETYPES = {"company_brand", "media_aggregator"}


@dataclass
class Verdict:
    user_id: str
    bucket: str
    reason: str
    keep_prob: float | None = None
    flags: list[str] = field(default_factory=list)


def following_count(store: Store) -> tuple[int, str]:
    """Current following count and its source.

    Uses the latest following snapshot. A live count recorded via
    set_live_following is used only if it was fetched at or after the latest
    snapshot; older live counts are ignored as stale.
    """
    snap = store.latest_snapshot()
    live = store.get_meta("live_following_count")
    live_at = parse_time(store.get_meta("live_following_fetched_at"))
    if snap is None:
        if live is not None:
            return int(live), "live"
        return 0, "none"
    snap_at = parse_time(snap["taken_at"])
    if live is not None and live_at is not None and (snap_at is None or live_at >= snap_at):
        return int(live), "live"
    return int(snap["member_count"]), "snapshot"


def _judge_confidence(judge: dict[str, Any] | None) -> float:
    try:
        return float((judge or {}).get("confidence", 0.0))
    except (TypeError, ValueError):
        return 0.0


def classify(
    f: AccountFeatures,
    cfg: Config,
    keep_prob: float | None = None,
    judge: dict[str, Any] | None = None,
) -> Verdict:
    keep_thr = float(cfg.policy_get("buckets", "likely_keep_prob"))
    cut_thr = float(cfg.policy_get("buckets", "likely_cut_prob"))
    prominent = int(cfg.policy_get("prominence", "prominent_followers"))
    strong_kinds = strong_kinds_from_config(cfg)
    on_pillar = f.pillar_total > 0
    off_topic = f.off_topic_total > 0 and not on_pillar

    # 1. Signal-driven protections (no explicit never_touch / kept overrides).
    if f.known_identity:
        return Verdict(f.user_id, PROTECT, "confirmed known identity", keep_prob)
    if f.affinity == "A2":
        why = []
        if f.readwise_saves >= int(cfg.policy_get("affinity", "strong_saves")):
            why.append(f"{f.readwise_saves} deduplicated Readwise saves")
        strong = sorted(set(f.engagement_kinds) & strong_kinds)
        if strong:
            why.append("you " + "/".join(strong) + " them")
        return Verdict(
            f.user_id, PROTECT, "strong affinity: " + (", ".join(why) or "A2"), keep_prob
        )

    # 2. Judge suggestion (optional). A high-confidence Protect verdict protects;
    #    otherwise the judge is supporting evidence only.
    judge_bucket = (judge or {}).get("suggested_bucket")
    if judge_bucket == PROTECT and _judge_confidence(judge) >= float(
        cfg.policy_get("buckets", "protect_confidence")
    ):
        return Verdict(
            f.user_id,
            PROTECT,
            "judge: high-confidence protect ("
            + str((judge or {}).get("reason") or "protect")
            + ")",
            keep_prob,
        )

    # 3. Likely keep: on-pillar builders, post-verified on-pillar, or high model prob.
    if (
        on_pillar
        and f.archetype in BUILDER_ARCHETYPES
        and (
            f.followers >= prominent
            or f.affinity == "A1"
            or f.post_topic_hits > 0
            or (keep_prob or 0) >= keep_thr
        )
    ):
        return Verdict(
            f.user_id,
            LIKELY_KEEP,
            f"on-pillar {f.archetype.replace('_', '/')} ({', '.join(f.top_pillars)})",
            keep_prob,
        )
    if (
        keep_prob is None
        and f.post_topic_hits > 0
        and not off_topic
        and f.archetype not in NOISE_ARCHETYPES
    ):
        return Verdict(
            f.user_id,
            LIKELY_KEEP,
            f"on-pillar posts ({', '.join(f.top_pillars)})",
            keep_prob,
        )
    if keep_prob is not None and keep_prob >= keep_thr and not off_topic:
        return Verdict(f.user_id, LIKELY_KEEP, f"model keep probability {keep_prob:.2f}", keep_prob)
    if judge_bucket == LIKELY_KEEP and (keep_prob is None or keep_prob >= cut_thr):
        return Verdict(
            f.user_id, LIKELY_KEEP, "judge: " + str(judge.get("reason") or "likely keep"), keep_prob
        )
    if judge_bucket == PROTECT:
        return Verdict(f.user_id, ASK, "judge suggests protect; confirm", keep_prob)

    # 4. Likely cut: off-pillar with no affinity, promo/noise archetypes, dormant.
    no_affinity = f.affinity == "A0"
    low_prob = keep_prob is None or keep_prob <= cut_thr
    if no_affinity and low_prob and judge_bucket not in {LIKELY_KEEP, PROTECT}:
        if off_topic:
            return Verdict(f.user_id, LIKELY_CUT, "off-topic and no engagement", keep_prob)
        if f.archetype in NOISE_ARCHETYPES and not on_pillar:
            return Verdict(
                f.user_id,
                LIKELY_CUT,
                f"{f.archetype.replace('_', ' ')} with no engagement",
                keep_prob,
            )
        if f.dormant and not on_pillar:
            return Verdict(f.user_id, LIKELY_CUT, "dormant and off-pillar", keep_prob)
        if not on_pillar and keep_prob is not None and keep_prob <= cut_thr:
            return Verdict(
                f.user_id,
                LIKELY_CUT,
                f"off-pillar, model keep probability {keep_prob:.2f}",
                keep_prob,
            )
        if not on_pillar and keep_prob is None and f.archetype == "unknown":
            return Verdict(f.user_id, LIKELY_CUT, "no topic match and no engagement", keep_prob)
        if judge_bucket == LIKELY_CUT and not on_pillar:
            return Verdict(
                f.user_id,
                LIKELY_CUT,
                "judge: " + str(judge.get("reason") or "likely cut"),
                keep_prob,
            )

    # 5. Everything else is uncertain.
    bits = []
    if on_pillar:
        bits.append("on-pillar (" + ", ".join(f.top_pillars) + ")")
    if f.affinity == "A1":
        bits.append("moderate affinity")
    if keep_prob is not None:
        bits.append(f"model {keep_prob:.2f}")
    if f.cached_post_count == 0:
        bits.append("no cached posts")
    if not f.description.strip():
        bits.append("empty bio")
    return Verdict(f.user_id, ASK, "; ".join(bits) or "uncertain", keep_prob)


def plan_cuts(
    verdicts: dict[str, Verdict],
    store: Store,
    cfg: Config,
    scores: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Summarize suggested cuts against the target, with a stale-count-safe backfill.

    Backfill from the Ask bucket only happens when a target is configured and the
    current following count (latest snapshot / fresh live count) is above it.
    Protected accounts are never backfilled.
    """
    count, source = following_count(store)
    target = cfg.policy.get("target_following")
    confident = [uid for uid, v in verdicts.items() if v.bucket == LIKELY_CUT]
    backfill: list[str] = []
    projected = count - len(confident)
    if target is not None and projected > int(target):
        need = projected - int(target)
        ask = [uid for uid, v in verdicts.items() if v.bucket == ASK]
        ask.sort(key=lambda u: (scores or {}).get(u, verdicts[u].keep_prob or 0.5))
        backfill = ask[:need]
    return {
        "following_count": count,
        "following_count_source": source,
        "target_following": target,
        "confident_cuts": confident,
        "backfill_cuts": backfill,
        "projected_following": projected - len(backfill),
    }
