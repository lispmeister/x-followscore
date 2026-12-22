"""Post-first, four-axis feature extraction.

Axes
----
1. **Topic pillar** - multi-label scores from word-boundary patterns in config,
   scored primarily from the account's authored/observed posts with the bio
   treated as a weak fallback/prior (default post_weight=1.0, bio_weight=0.25).
2. **Account archetype** - builder/researcher, founder/operator, domain analyst,
   curator/commentator, company/brand, media/aggregator, dormant.
3. **Personal affinity** - A2 strong, A1 moderate, A0 none, plus an optional
   user-confirmed known_identity flag. Readwise saves are counted as
   deduplicated canonical sources with tiered thresholds. Strong X engagements
   default to like, repost, reply, quote, and dm.
4. **Feed cost** - posting volume, dormancy, post-derived repost/reply ratio,
   and noise flags (reported, but not a model input: see below).

Label-leak guard: past keep/cut decisions NEVER mutate model input features
such as affinity_a2. Decisions are strictly training labels and judge few-shot
examples; they are never policy-layer overrides.

Post-cache invariance: how many posts happen to be cached for an account, and
from which capture source, is an artifact of data collection, not a property of
the account. Model inputs therefore never include cached post counts or
availability, post-derived topic and off-topic signals are averaged per post,
post topic relevance is the share of posts that hit a pillar, and feed cost
(whose repost/reply component depends on the capture source) is not a model
input. Fetching more posts can change a score only through what the posts say.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from .config import Config
from .evidence import LABELS, MIN_REVIEW_POSTS, parse_event_time
from .identity import valid_user_id
from .ingest import deduplicated_save_counts, parse_time
from .store import Store

ARCHETYPES = [
    "builder_researcher",
    "founder_operator",
    "domain_analyst",
    "curator_commentator",
    "company_brand",
    "media_aggregator",
    "dormant",
    "unknown",
]

STRONG_KINDS = {"like", "repost", "reply", "quote", "dm"}
WEAK_KINDS = {"bookmark", "mention"}
ALL_ENGAGEMENT_KINDS = STRONG_KINDS | WEAK_KINDS


def strong_kinds_from_config(cfg: Config) -> set[str]:
    raw = cfg.policy_get("affinity", "strong_kinds")
    if raw is not None:
        return {str(k).strip().lower() for k in raw if str(k).strip()}
    return set(STRONG_KINDS)


def _days_between(later: datetime, earlier: datetime | None) -> float | None:
    if earlier is None:
        return None
    return max(0.0, (later - earlier).total_seconds() / 86400.0)


def decay(days: float | None, half_life: float) -> float:
    if days is None:
        return 0.0
    return 0.5 ** (days / max(half_life, 1e-6))


def profile_text(acct: dict[str, Any]) -> str:
    return " ".join(
        str(acct.get(k) or "") for k in ("name", "username", "description", "url")
    ).replace("_", " ")


def _clean_snippet(text: str, max_len: int = 240) -> str:
    flat = re.sub(r"\s+", " ", text).strip()
    if len(flat) <= max_len:
        return flat
    return flat[: max_len - 1].rstrip() + "…"


def topic_scores(text: str, cfg: Config) -> dict[str, float]:
    scores: dict[str, float] = {}
    for g in cfg.pillars:
        if g.regex is None or not text:
            scores[g.name] = 0.0
            continue
        hits = len({m.group(0).lower() for m in g.regex.finditer(text)})
        scores[g.name] = g.weight * (1.0 - math.exp(-hits)) if hits else 0.0
    return scores


def mean_post_scores(post_texts: list[str], cfg: Config, scorer: Any) -> dict[str, float]:
    """Average of a per-post scorer over the cached posts (0 when there are none)."""
    groups = cfg.pillars if scorer is topic_scores else cfg.off_topic
    if not post_texts:
        return {g.name: 0.0 for g in groups}
    per_post = [scorer(t, cfg) for t in post_texts]
    return {g.name: sum(p[g.name] for p in per_post) / len(per_post) for g in groups}


def off_topic_scores(text: str, cfg: Config) -> dict[str, float]:
    scores: dict[str, float] = {}
    for g in cfg.off_topic:
        if g.regex is None or not text:
            scores[g.name] = 0.0
            continue
        hits = len(g.regex.findall(text))
        scores[g.name] = g.weight * min(hits, 3) / 3.0 if hits else 0.0
    return scores


def classify_archetype(acct: dict[str, Any], cfg: Config, dormant: bool) -> str:
    text = " ".join(str(acct.get(k) or "") for k in ("name", "description"))
    for name in cfg.archetype_priority:
        rx = cfg.archetype_patterns.get(name)
        if rx is not None and rx.search(text):
            return name
    if dormant:
        return "dormant"
    return "unknown"


def affinity_tier(
    saves: int,
    kinds: set[str],
    cfg: Config,
) -> str:
    """Compute personal affinity tier purely from observed engagement & saves.

    Never reads past keep/cut decisions, preventing label leakage into model
    features.
    """
    strong_saves = int(cfg.policy_get("affinity", "strong_saves"))
    moderate_saves = int(cfg.policy_get("affinity", "moderate_saves"))
    strong_kinds = strong_kinds_from_config(cfg)
    weak_kinds = (ALL_ENGAGEMENT_KINDS | set(kinds)) - strong_kinds
    if saves >= strong_saves or (kinds & strong_kinds):
        return "A2"
    if saves >= moderate_saves or (kinds & weak_kinds):
        return "A1"
    return "A0"


def timeline_summary(posts: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Descriptive only. A like or bookmark alone is not a timeline sample."""
    timeline = [p for p in posts if p.get("on_timeline") and p.get("text")]
    n = len(timeline)
    if n < MIN_REVIEW_POSTS:
        return None
    dates = [d for p in timeline if (d := parse_event_time(p.get("created_at")))]
    span = (max(dates) - min(dates)).total_seconds() / 86400 if dates else 0
    return {
        "texts": n,
        "repost_share": sum(bool(p.get("is_repost")) for p in timeline) / n,
        "reply_share": sum(bool(p.get("is_reply")) for p in timeline) / n,
        "link_share": sum(bool(re.search(r"https?://", p["text"], re.I)) for p in timeline) / n,
        "over_280_share": sum(len(p["text"]) > 280 for p in timeline) / n,
        "sample_posts_per_day": (n - 1) / span if span >= 1 and len(dates) == n else None,
    }


@dataclass
class AccountFeatures:
    user_id: str
    username: str
    name: str
    description: str
    followers: int
    pillars: dict[str, float] = field(default_factory=dict)
    off_topic: dict[str, float] = field(default_factory=dict)
    archetype: str = "unknown"
    affinity: str = "A0"
    known_identity: bool = False
    readwise_saves: int = 0
    engagement_kinds: dict[str, int] = field(default_factory=dict)
    engagement_recency: float = 0.0
    save_recency: float = 0.0
    days_since_last_post: float | None = None
    dormant: bool = False
    posts_per_day: float | None = None
    high_volume: bool = False
    cached_post_count: int = 0
    post_topic_hits: int = 0
    bio_topic_hits: int = 0
    repost_ratio: float | None = None
    reply_ratio: float | None = None
    repost_heavy: bool = False
    post_topic_rate: float = 0.0
    recent_posts: list[str] = field(default_factory=list)
    protected: bool = False
    decision: str | None = None
    never_touch: bool = False
    currently_followed: bool = True
    timeline: dict[str, Any] | None = None
    # Training metadata only. Never exposed to the predictor or scoring reports.
    decided_at: datetime | None = None
    prior_judge: dict[str, Any] | None = None

    @property
    def pillar_total(self) -> float:
        return sum(self.pillars.values())

    @property
    def top_pillars(self) -> list[str]:
        return [k for k, v in sorted(self.pillars.items(), key=lambda kv: -kv[1]) if v > 0][:3]

    @property
    def off_topic_total(self) -> float:
        return sum(self.off_topic.values())

    def feed_cost(self) -> float:
        cost = 0.0
        if self.high_volume:
            cost += 0.5
        if self.dormant:
            cost += 0.3
        if self.repost_heavy:
            cost += 0.3
        cost += min(self.off_topic_total, 1.0) * 0.5
        return min(cost, 1.5)

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "username": self.username,
            "name": self.name,
            "followers": self.followers,
            "pillars": {k: round(v, 4) for k, v in self.pillars.items()},
            "off_topic": {k: round(v, 4) for k, v in self.off_topic.items()},
            "archetype": self.archetype,
            "affinity": self.affinity,
            "known_identity": self.known_identity,
            "readwise_saves": self.readwise_saves,
            "engagement_kinds": self.engagement_kinds,
            "engagement_recency": round(self.engagement_recency, 4),
            "save_recency": round(self.save_recency, 4),
            "days_since_last_post": self.days_since_last_post,
            "dormant": self.dormant,
            "cached_post_count": self.cached_post_count,
            "post_topic_hits": self.post_topic_hits,
            "bio_topic_hits": self.bio_topic_hits,
            "repost_ratio": self.repost_ratio,
            "reply_ratio": self.reply_ratio,
            "repost_heavy": self.repost_heavy,
            "post_topic_rate": round(self.post_topic_rate, 4),
            "protected": self.protected,
            "recent_posts": self.recent_posts,
            "feed_cost": round(self.feed_cost(), 4),
            "timeline": self.timeline,
            "decision": self.decision,
            "never_touch": self.never_touch,
            "currently_followed": self.currently_followed,
        }


def feature_signature(cfg: Config) -> str:
    """Include feature semantics that can change without renaming columns."""
    spec = {
        "extractor": 2,
        "pillars": [(g.name, g.weight, g.patterns) for g in cfg.pillars],
        "off_topic": [(g.name, g.weight, g.patterns) for g in cfg.off_topic],
        "archetypes": [
            (key, cfg.archetype_patterns[key].pattern if key in cfg.archetype_patterns else None)
            for key in cfg.archetype_priority
        ],
        "signals": cfg.policy["signals"],
        "affinity": cfg.policy["affinity"],
        "recency": cfg.policy["recency"],
    }
    return hashlib.sha256(json.dumps(spec, sort_keys=True, allow_nan=False).encode()).hexdigest()


def model_feature_names(cfg: Config) -> list[str]:
    names = [f"pillar:{g.name}" for g in cfg.pillars]
    names += [f"off_topic:{g.name}" for g in cfg.off_topic]
    names += [f"archetype:{a}" for a in ARCHETYPES]
    names += [
        "affinity_a1",
        "affinity_a2",
        "known_identity",
        "log_readwise_saves",
        "engagement_recency",
        "save_recency",
        "strong_engagement",
        "weak_engagement",
        "log_followers",
        "dormant",
        "bio_missing",
        "post_topic_rate",
        "bio_topic_hits",
    ]
    return names


def model_vector(f: AccountFeatures, cfg: Config) -> list[float]:
    vec = [f.pillars.get(g.name, 0.0) for g in cfg.pillars]
    vec += [f.off_topic.get(g.name, 0.0) for g in cfg.off_topic]
    vec += [1.0 if f.archetype == a else 0.0 for a in ARCHETYPES]
    kinds = set(f.engagement_kinds)
    strong_kinds = strong_kinds_from_config(cfg)
    weak_kinds = (ALL_ENGAGEMENT_KINDS | kinds) - strong_kinds
    vec += [
        1.0 if f.affinity == "A1" else 0.0,
        1.0 if f.affinity == "A2" else 0.0,
        1.0 if f.known_identity else 0.0,
        math.log1p(f.readwise_saves),
        f.engagement_recency,
        f.save_recency,
        1.0 if kinds & strong_kinds else 0.0,
        1.0 if kinds & weak_kinds else 0.0,
        math.log1p(max(f.followers, 0)) / math.log1p(10_000_000),
        1.0 if f.dormant else 0.0,
        1.0 if not (f.description or "").strip() else 0.0,
        float(f.post_topic_rate),
        float(f.bio_topic_hits),
    ]
    return vec


def latest_decisions(store: Store) -> dict[str, dict[str, Any]]:
    """Latest decision per account (by user_id), plus never_touch / known flags."""
    out: dict[str, dict[str, Any]] = {}
    for d in store.decisions():
        uid = d["user_id"]
        if not uid:
            continue
        slot = out.setdefault(
            uid,
            {
                "decision": None,
                "decided_at": None,
                "never_touch": False,
                "known_identity": False,
                "kept_ever": False,
            },
        )
        kind = d["decision"]
        if kind == "never_touch":
            slot["never_touch"] = True
            continue
        if kind == "known_identity":
            slot["known_identity"] = True
            continue
        if kind not in {"keep", "cut", "approved_cut"}:
            continue
        if kind == "keep":
            slot["kept_ever"] = True
        slot["decision"] = kind
        slot["decided_at"] = d["decided_at"]
    return out


def build_features(
    store: Store,
    cfg: Config,
    *,
    account_ids: set[str] | None = None,
    now: datetime | None = None,
) -> dict[str, AccountFeatures]:
    """Build post-first four-axis features for the given accounts (default: current follows)."""
    now = now or datetime.now(UTC)
    current = store.current_following_ids()
    ids = account_ids if account_ids is not None else current
    saves = deduplicated_save_counts(store)
    decisions = latest_decisions(store)
    posts_by_user = store.account_posts_by_user(ids)
    handle_to_id = store.historical_handles()
    eng: dict[str, dict[str, Any]] = {}
    for e in store.engagements():
        uid = e["user_id"] or handle_to_id.get((e["username"] or "").lower())
        if not uid or e["kind"].endswith("_unresolved"):
            continue
        slot = eng.setdefault(uid, {"kinds": {}, "last": None})
        slot["kinds"][e["kind"]] = slot["kinds"].get(e["kind"], 0) + 1
        if e["occurred_at"] and (slot["last"] is None or e["occurred_at"] > slot["last"]):
            slot["last"] = e["occurred_at"]

    return {
        uid: _account_features(
            cfg,
            now,
            uid,
            store.historical_profile(uid),
            posts_by_user.get(uid, []),
            eng.get(uid, {"kinds": {}, "last": None}),
            saves.get(uid, {"saves": 0, "last_saved_at": None}),
            decisions.get(uid, {}),
            uid in current,
        )
        for uid in sorted(ids)
    }


def _account_features(
    cfg: Config,
    now: datetime,
    uid: str,
    acct: dict[str, Any],
    posts: list[dict[str, Any]],
    e: dict[str, Any],
    s: dict[str, Any],
    dec: dict[str, Any],
    following: bool,
) -> AccountFeatures:
    """Apply exactly the same extractor to current and frozen evidence."""
    half_life = float(cfg.policy_get("recency", "engagement_half_life_days"))
    dormant_after = float(cfg.policy_get("recency", "dormant_after_days"))
    high_volume = float(cfg.policy_get("feed_cost", "high_volume_posts_per_day"))
    repost_heavy_thr = float(cfg.policy_get("feed_cost", "repost_heavy_ratio", default=0.7))
    post_weight = float(cfg.policy_get("signals", "post_weight", default=1.0))
    bio_weight = float(cfg.policy_get("signals", "bio_weight", default=0.25))

    bio_text = profile_text(acct)
    post_texts = [p["text"] for p in posts if p.get("text")]
    # Per-post averaging: scoring all posts joined together lets distinct keyword
    # hits accumulate with the number of cached posts, so fetching more posts
    # inflated topic signals. The mean per-post score depends on what the posts
    # say, not on how many were cached.

    bio_pillars = topic_scores(bio_text, cfg)
    post_pillars = mean_post_scores(post_texts, cfg, topic_scores)
    pillars = {
        g.name: min(g.weight, post_weight * post_pillars[g.name] + bio_weight * bio_pillars[g.name])
        for g in cfg.pillars
    }

    bio_off = off_topic_scores(bio_text, cfg)
    post_off = mean_post_scores(post_texts, cfg, off_topic_scores)
    off_topic = {
        g.name: min(g.weight, post_weight * post_off[g.name] + bio_weight * bio_off[g.name])
        for g in cfg.off_topic
    }

    post_topic_hits = sum(1 for v in post_pillars.values() if v > 0)
    bio_topic_hits = sum(1 for v in bio_pillars.values() if v > 0)
    post_topic_rate = (
        sum(1 for t in post_texts if any(v > 0 for v in topic_scores(t, cfg).values()))
        / len(post_texts)
        if post_texts
        else 0.0
    )
    cached_post_count = len(post_texts)
    repost_ratio = (
        round(sum(1 for p in posts if p.get("is_repost")) / len(posts), 4) if posts else None
    )
    reply_ratio = (
        round(sum(1 for p in posts if p.get("is_reply")) / len(posts), 4) if posts else None
    )
    repost_heavy = bool(
        len(posts) >= 3
        and repost_ratio is not None
        and reply_ratio is not None
        and (repost_ratio + reply_ratio) >= repost_heavy_thr
    )
    recent_posts = [_clean_snippet(t) for t in post_texts[:5]]

    last_post = parse_time(acct.get("last_post_at"))
    if posts and posts[0].get("created_at"):
        newest_cached = parse_time(posts[0]["created_at"])
        if newest_cached and (last_post is None or newest_cached > last_post):
            last_post = newest_cached
    days_since = _days_between(now, last_post)
    created = parse_time(acct.get("created_at"))
    age_days = _days_between(now, created)
    ppd = None
    if acct.get("post_count") is not None and age_days and age_days > 0:
        ppd = float(acct["post_count"]) / age_days
    dormant = days_since is not None and days_since > dormant_after
    f = AccountFeatures(
        user_id=uid,
        username=acct.get("username") or "",
        name=acct.get("name") or "",
        description=acct.get("description") or "",
        followers=int(acct.get("followers_count") or 0),
        pillars=pillars,
        off_topic=off_topic,
        readwise_saves=int(s["saves"]),
        engagement_kinds=dict(e["kinds"]),
        engagement_recency=decay(_days_between(now, parse_time(e["last"])), half_life)
        if e["last"]
        else 0.0,
        save_recency=decay(_days_between(now, parse_time(s["last_saved_at"])), half_life)
        if s["last_saved_at"]
        else 0.0,
        days_since_last_post=round(days_since, 1) if days_since is not None else None,
        dormant=dormant,
        posts_per_day=round(ppd, 3) if ppd is not None else None,
        high_volume=ppd is not None and ppd >= high_volume,
        cached_post_count=cached_post_count,
        post_topic_hits=post_topic_hits,
        bio_topic_hits=bio_topic_hits,
        repost_ratio=repost_ratio,
        reply_ratio=reply_ratio,
        repost_heavy=repost_heavy,
        post_topic_rate=post_topic_rate,
        recent_posts=recent_posts,
        protected=bool(acct.get("protected")),
        decision=dec.get("decision"),
        never_touch=bool(dec.get("never_touch")),
        known_identity=bool(dec.get("known_identity")),
        currently_followed=following,
        timeline=timeline_summary(posts),
    )
    f.archetype = classify_archetype(acct, cfg, dormant)
    # Label-leak guard: never pass logged_keep / dec["kept_ever"] into affinity_tier.
    f.affinity = affinity_tier(f.readwise_saves, set(e["kinds"]), cfg)
    return f


def training_rows(
    store: Store, cfg: Config, now: datetime | None = None, *, observed_only: bool = False
) -> tuple[list[AccountFeatures], list[int], list[float], dict[str, Any]]:
    """One current, explicit label per numeric account with sufficient frozen evidence.

    Choose the latest correction before checking eligibility. Never fall back
    to a superseded keep/cut or substitute a current profile for a missing one.
    """
    now = now or datetime.now(UTC)
    half_life = float(cfg.policy_get("recency", "decision_half_life_days"))
    rows = []
    labels = []
    weights = []
    info = {
        "positives": 0,
        "negatives": 0,
        "negatives_missing_bio": 0,
        "decision_rows": 0,
        "non_labels": 0,
        "superseded": 0,
        "invalid_id": 0,
        "unresolved": 0,
        "missing_profile": 0,
        "missing_evidence": 0,
        "insufficient_posts": 0,
        "undated": 0,
        "future": 0,
        "observed": 0,
        "reconstructed": 0,
        "excluded_reconstructed": 0,
    }
    latest = {}
    for d in store.decisions():
        info["decision_rows"] += 1
        if d["decision"] not in LABELS:
            info["non_labels"] += 1
            continue
        uid = d["user_id"]
        if not valid_user_id(uid):
            info["invalid_id" if uid else "unresolved"] += 1
            continue
        when = parse_event_time(d["decided_at"])
        if not when:
            info["undated"] += 1
            continue
        if when > now:
            info["future"] += 1
            continue
        if uid in latest:
            info["superseded"] += 1
        candidate = (when, d["decision_id"], d["decision"])
        if uid not in latest or candidate > latest[uid]:
            latest[uid] = candidate

    for uid in sorted(latest):
        when, decision_id, decision = latest[uid]
        evidence = store.conn.execute(
            "SELECT origin, evidence_json FROM decision_evidence WHERE decision_id=? AND user_id=?",
            (decision_id, uid),
        ).fetchone()
        if evidence is None:
            info["missing_evidence"] += 1
            continue
        origin, raw = evidence
        if observed_only and origin != "observed":
            info["excluded_reconstructed"] += 1
            continue
        snapshot = json.loads(raw)
        if snapshot["profile"].get("user_id") != uid:
            info["missing_profile"] += 1
            continue
        if sum(bool(p.get("text")) for p in snapshot["posts"]) < MIN_REVIEW_POSTS:
            info["insufficient_posts"] += 1
            continue
        f = _account_features(
            cfg,
            when,
            uid,
            snapshot["profile"],
            snapshot["posts"],
            snapshot["engagement"],
            snapshot["saves"],
            {"known_identity": snapshot["known_identity"], "decision": decision},
            False,
        )
        f.decided_at = when
        f.prior_judge = snapshot.get("judge")
        rows.append(f)
        labels.append(int(decision == "keep"))
        weights.append(max(decay(_days_between(now, when), half_life), 0.05))
        info[origin] += 1
        if decision == "keep":
            info["positives"] += 1
        else:
            info["negatives"] += 1
            if not f.description.strip():
                info["negatives_missing_bio"] += 1
    info["eligible"] = len(rows)
    info["excluded"] = info["decision_rows"] - info["non_labels"] - info["superseded"] - len(rows)
    return rows, labels, weights, info
