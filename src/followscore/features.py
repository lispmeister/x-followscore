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
   and noise flags.

Label-leak guard: past keep/cut decisions NEVER mutate model input features
such as affinity_a2. Decisions are strictly training labels and judge few-shot
examples; they are never policy-layer overrides.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from .config import Config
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
    if raw:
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
    recent_posts: list[str] = field(default_factory=list)
    decision: str | None = None
    never_touch: bool = False
    currently_followed: bool = True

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
            "recent_posts": self.recent_posts,
            "feed_cost": round(self.feed_cost(), 4),
            "decision": self.decision,
            "never_touch": self.never_touch,
            "currently_followed": self.currently_followed,
        }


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
        "feed_cost",
        "bio_missing",
        "has_posts",
        "log_cached_posts",
        "post_topic_hits",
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
        f.feed_cost(),
        1.0 if not (f.description or "").strip() else 0.0,
        1.0 if f.cached_post_count > 0 else 0.0,
        math.log1p(f.cached_post_count),
        float(f.post_topic_hits),
        float(f.bio_topic_hits),
    ]
    return vec


def latest_decisions(store: Store) -> dict[str, dict[str, Any]]:
    """Latest decision per account (by user_id), plus never_touch / known flags."""
    handle_to_id = {
        a["username"].lower(): a["user_id"] for a in store.all_accounts() if a.get("username")
    }
    out: dict[str, dict[str, Any]] = {}
    for d in store.decisions():
        uid = d["user_id"] or (handle_to_id.get((d["username"] or "").lower()))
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
    handle_to_id = {
        a["username"].lower(): a["user_id"] for a in store.all_accounts() if a.get("username")
    }
    eng: dict[str, dict[str, Any]] = {}
    for e in store.engagements():
        uid = e["user_id"] or handle_to_id.get((e["username"] or "").lower())
        if not uid or e["kind"].endswith("_unresolved"):
            continue
        slot = eng.setdefault(uid, {"kinds": {}, "last": None})
        slot["kinds"][e["kind"]] = slot["kinds"].get(e["kind"], 0) + 1
        if e["occurred_at"] and (slot["last"] is None or e["occurred_at"] > slot["last"]):
            slot["last"] = e["occurred_at"]

    half_life = float(cfg.policy_get("recency", "engagement_half_life_days"))
    dormant_after = float(cfg.policy_get("recency", "dormant_after_days"))
    high_volume = float(cfg.policy_get("feed_cost", "high_volume_posts_per_day"))
    repost_heavy_thr = float(cfg.policy_get("feed_cost", "repost_heavy_ratio", default=0.7))
    post_weight = float(cfg.policy_get("signals", "post_weight", default=1.0))
    bio_weight = float(cfg.policy_get("signals", "bio_weight", default=0.25))

    out: dict[str, AccountFeatures] = {}
    for uid in sorted(ids):
        acct = store.historical_profile(uid)
        bio_text = profile_text(acct)
        posts = posts_by_user.get(uid, [])
        post_texts = [p["text"] for p in posts if p.get("text")]
        posts_joined = "\n".join(post_texts)

        bio_pillars = topic_scores(bio_text, cfg)
        post_pillars = topic_scores(posts_joined, cfg)
        pillars = {
            g.name: min(
                g.weight, post_weight * post_pillars[g.name] + bio_weight * bio_pillars[g.name]
            )
            for g in cfg.pillars
        }

        bio_off = off_topic_scores(bio_text, cfg)
        post_off = off_topic_scores(posts_joined, cfg)
        off_topic = {
            g.name: min(g.weight, post_weight * post_off[g.name] + bio_weight * bio_off[g.name])
            for g in cfg.off_topic
        }

        post_topic_hits = sum(1 for v in post_pillars.values() if v > 0)
        bio_topic_hits = sum(1 for v in bio_pillars.values() if v > 0)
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
        e = eng.get(uid, {"kinds": {}, "last": None})
        s = saves.get(uid, {"saves": 0, "last_saved_at": None})
        dec = decisions.get(uid, {})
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
            recent_posts=recent_posts,
            decision=dec.get("decision"),
            never_touch=bool(dec.get("never_touch")),
            known_identity=bool(dec.get("known_identity")),
            currently_followed=uid in current,
        )
        f.archetype = classify_archetype(acct, cfg, dormant)
        # Label-leak guard: never pass logged_keep / dec["kept_ever"] into affinity_tier.
        f.affinity = affinity_tier(f.readwise_saves, set(e["kinds"]), cfg)
        out[uid] = f
    return out


def training_rows(
    store: Store, cfg: Config, now: datetime | None = None
) -> tuple[list[AccountFeatures], list[int], list[float], dict[str, int]]:
    """Labelled rows from decision history, including unfollowed accounts.

    Negative rows keep the bio recorded in earlier snapshots (never blank).
    kept -> 1; cut and approved_cut -> 0.
    """
    now = now or datetime.now(UTC)
    decisions = latest_decisions(store)
    labelled = {
        uid: d for uid, d in decisions.items() if d["decision"] in {"keep", "cut", "approved_cut"}
    }
    feats = build_features(store, cfg, account_ids=set(labelled), now=now)
    half_life = float(cfg.policy_get("recency", "decision_half_life_days"))
    rows: list[AccountFeatures] = []
    labels: list[int] = []
    weights: list[float] = []
    info = {"positives": 0, "negatives": 0, "negatives_missing_bio": 0, "missing_profile": 0}
    for uid, d in labelled.items():
        f = feats[uid]
        if store.get_account(uid) is None:
            info["missing_profile"] += 1
        y = 1 if d["decision"] == "keep" else 0
        rows.append(f)
        labels.append(y)
        weights.append(max(decay(_days_between(now, parse_time(d["decided_at"])), half_life), 0.05))
        if y:
            info["positives"] += 1
        else:
            info["negatives"] += 1
            if not f.description.strip():
                info["negatives_missing_bio"] += 1
    return rows, labels, weights, info
