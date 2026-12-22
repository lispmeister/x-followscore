"""Map four-axis signals, model probability and judge output to buckets.

There are no explicit hard overrides. Protect is driven only by signals:
behavioral strong affinity (A2), an explicitly flagged known_identity, or a
high-confidence Protect verdict from the judge. Logged keep / cut decisions are
training labels and judge few-shot examples only, and legacy never_touch rows
are ignored.

Buckets: Protect, Likely keep, Ask, Likely cut.

Order of rules:
1. known_identity -> Protect; strong affinity (A2) -> Protect.
2. Locked/private X account (``protected``) -> Likely cut, unless step 1 applies
   (policy ``protected_account_cut``, on by default).
3. High-confidence judge Protect -> Protect.
4. Judge Likely cut at/above ``judge_cut_confidence`` -> Likely cut. A
   lower-confidence judge Likely cut never ends up in Likely keep (Ask at most).
5. Model / heuristic Likely keep rules.
6. Judge Likely keep -> Likely keep. A judge verdict below ``judge_cut_confidence``
   that disagrees with a Likely cut rule moves the account to Ask.
7. Likely cut rules.
8. Ask.

Judge verdicts read the account's recent posts, so a confident judge verdict is
not overridden by the model's probability in either direction.

The live following count comes from the latest snapshot (or a freshly recorded
live count), never from a stale side file, so cut backfill cannot be triggered
by an outdated number.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import Config
from .evidence import MIN_REVIEW_POSTS
from .features import AccountFeatures, strong_kinds_from_config
from .ingest import parse_time
from .judge import valid_confidence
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


def classify(
    f: AccountFeatures,
    cfg: Config,
    keep_prob: float | None = None,
    judge: dict[str, Any] | None = None,
) -> Verdict:
    verdict = _classify(f, cfg, keep_prob, judge)
    if verdict.bucket in {ASK, LIKELY_CUT} and f.cached_post_count < MIN_REVIEW_POSTS:
        verdict.flags.append("needs_posts")
    return verdict


def _classify(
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

    # 2. Locked/private (protected) X account: strong signal to unfollow, unless
    #    the user has strong personal affinity or knows the person.
    if f.protected and bool(cfg.policy_get("protected_account_cut", default=True)):
        return Verdict(
            f.user_id,
            LIKELY_CUT,
            "account is private/protected (locked account)",
            keep_prob,
            ["protected"],
        )

    # 3. Judge suggestion (optional). A high-confidence Protect verdict protects.
    if judge and not valid_confidence(judge.get("confidence", 0.0)):
        judge = None  # Ignore malformed labels already saved by older versions.
    judge_bucket = (judge or {}).get("suggested_bucket")
    judge_conf = (judge or {}).get("confidence", 0.0)
    cut_conf = float(cfg.policy_get("buckets", "judge_cut_confidence", default=0.60))
    judge_reason = str((judge or {}).get("reason") or "")
    if judge_bucket == PROTECT and judge_conf >= float(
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

    # 4. Confident judge cut, decided after reading the account's recent posts.
    if judge_bucket == LIKELY_CUT and judge_conf >= cut_conf:
        return Verdict(
            f.user_id,
            LIKELY_CUT,
            "judge: " + (judge_reason or "likely cut"),
            keep_prob,
        )

    verdict = _decide(
        f,
        cfg,
        keep_prob,
        judge_bucket,
        judge_conf,
        cut_conf,
        judge_reason,
        on_pillar,
        off_topic,
        keep_thr,
        cut_thr,
        prominent,
    )
    # A low-confidence judge cut must never leave the account in Likely keep.
    if verdict.bucket == LIKELY_KEEP and judge_bucket == LIKELY_CUT:
        return Verdict(
            f.user_id,
            ASK,
            "judge suggests cut (low confidence); confirm"
            + (f": {judge_reason}" if judge_reason else ""),
            keep_prob,
        )
    return verdict


def _decide(
    f: AccountFeatures,
    cfg: Config,
    keep_prob: float | None,
    judge_bucket: str | None,
    judge_conf: float,
    cut_conf: float,
    judge_reason: str,
    on_pillar: bool,
    off_topic: bool,
    keep_thr: float,
    cut_thr: float,
    prominent: int,
) -> Verdict:
    # 5. Likely keep: on-pillar builders, post-verified on-pillar, or high model prob.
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
    if judge_bucket == LIKELY_KEEP and judge_conf >= cut_conf:
        return Verdict(
            f.user_id, LIKELY_KEEP, "judge: " + (judge_reason or "likely keep"), keep_prob
        )
    if judge_bucket == PROTECT:
        return Verdict(f.user_id, ASK, "judge suggests protect; confirm", keep_prob)

    verdict = _likely_cut_or_ask(
        f, cfg, keep_prob, judge_bucket, on_pillar, off_topic, cut_thr, judge_reason
    )
    # A judge keep verdict that disagrees with a Likely cut rule is surfaced as Ask.
    if verdict.bucket == LIKELY_CUT and judge_bucket in {LIKELY_KEEP, PROTECT}:
        return Verdict(
            f.user_id,
            ASK,
            "judge suggests keep; confirm" + (f": {judge_reason}" if judge_reason else ""),
            keep_prob,
        )
    return verdict


def _likely_cut_or_ask(
    f: AccountFeatures,
    cfg: Config,
    keep_prob: float | None,
    judge_bucket: str | None,
    on_pillar: bool,
    off_topic: bool,
    cut_thr: float,
    judge_reason: str,
) -> Verdict:
    # Likely cut: off-pillar with no affinity, promo/noise archetypes, dormant.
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
                "judge: " + (judge_reason or "likely cut"),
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
    unresolved = {uid for uid, v in verdicts.items() if "needs_posts" in v.flags}
    confident = [
        uid for uid, v in verdicts.items() if v.bucket == LIKELY_CUT and uid not in unresolved
    ]
    backfill: list[str] = []
    projected = max(0, count - len(confident))
    if target is not None and projected > int(target):
        need = projected - int(target)
        ask = [uid for uid, v in verdicts.items() if v.bucket == ASK and uid not in unresolved]

        def probability(uid: str) -> float:
            p = (scores or {}).get(uid, verdicts[uid].keep_prob)
            return 0.5 if p is None else p

        ask.sort(key=probability)
        backfill = ask[:need]
    return {
        "following_count": count,
        "following_count_source": source,
        "target_following": target,
        "unresolved": sorted(unresolved),
        "confident_cuts": confident,
        "backfill_cuts": backfill,
        "projected_following": projected - len(backfill),
    }
