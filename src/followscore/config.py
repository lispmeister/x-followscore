"""Configuration loading and private-directory resolution.

Private data and private configuration live *outside* the repository:

* ``FOLLOWSCORE_DATA_DIR``   - snapshots, exports, decision logs, SQLite store,
  and (by default) ``$FOLLOWSCORE_DATA_DIR/config/``
* ``FOLLOWSCORE_CONFIG_DIR`` - optional override for private ``interests.yaml`` /
  ``policy.yaml``

Resolution order for private config:
1. explicit ``--config-dir`` override
2. ``FOLLOWSCORE_CONFIG_DIR`` environment variable
3. ``$FOLLOWSCORE_DATA_DIR/config/`` (when ``interests.yaml`` or ``policy.yaml`` exists)
4. generic ``config/*.example.yaml`` files shipped with the repository / package
"""

from __future__ import annotations

import copy
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"
PACKAGED_CONFIG_DIR = Path(__file__).resolve().parent / "examples"

DEFAULT_POLICY: dict[str, Any] = {
    "signals": {
        "post_weight": 1.0,
        "bio_weight": 0.25,
    },
    "affinity": {
        "strong_saves": 5,
        "moderate_saves": 1,
        "strong_kinds": ["like", "repost", "reply", "quote", "dm"],
    },
    "recency": {
        "engagement_half_life_days": 180,
        "decision_half_life_days": 365,
        "dormant_after_days": 365,
    },
    "feed_cost": {
        "high_volume_posts_per_day": 20,
        "repost_heavy_ratio": 0.7,
    },
    "model": {"l2": 1.0, "folds": 5, "seed": 7, "min_labels_per_class": 10},
    "buckets": {
        "likely_keep_prob": 0.60,
        "likely_cut_prob": 0.40,
        "protect_confidence": 0.80,
        "judge_cut_confidence": 0.60,
        "ask_batch_size": 20,
    },
    "prominence": {"prominent_followers": 50000},
    # Locked/private (protected) X accounts are a strong signal to unfollow:
    # route them to Likely cut unless they have A2 affinity or known_identity.
    "protected_account_cut": True,
    # Safe unfollow execution: offline queue pacing and rate-limit log.
    # followscore never performs unfollows itself; these limits tell the
    # browser-driving agent how many approved unfollows are allowed right now
    # and how long to wait between them.
    "execution": {
        "max_per_15m": 38,
        "max_per_hour": 100,
        "rate_limit_backoff_minutes": 180,
        "min_delay_seconds": 4,
        "max_delay_seconds": 12,
    },
    "target_following": None,
}

DEFAULT_INTERESTS: dict[str, Any] = {"pillars": {}, "off_topic": {}, "archetypes": {}}


def data_dir(override: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the private data directory."""
    if override:
        return Path(override).expanduser()
    env = os.environ.get("FOLLOWSCORE_DATA_DIR")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".local" / "share" / "followscore"


def config_dir(
    override: str | os.PathLike[str] | None = None,
    data_override: str | os.PathLike[str] | None = None,
) -> Path | None:
    """Resolve the private config directory.

    Checks explicit override, then ``FOLLOWSCORE_CONFIG_DIR``, then
    ``$FOLLOWSCORE_DATA_DIR/config/`` if a private YAML file exists there.
    """
    if override:
        return Path(override).expanduser()
    env = os.environ.get("FOLLOWSCORE_CONFIG_DIR")
    if env:
        return Path(env).expanduser()
    candidate = data_dir(data_override) / "config"
    if (candidate / "interests.yaml").is_file() or (candidate / "policy.yaml").is_file():
        return candidate
    return None


def db_path(data: Path) -> Path:
    return data / "followscore.db"


def _deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return loaded


def _find_config(name: str, cfg_dir: Path | None) -> Path | None:
    candidates: list[Path] = []
    if cfg_dir is not None:
        candidates += [cfg_dir / f"{name}.yaml", cfg_dir / f"{name}.example.yaml"]
    candidates.append(REPO_CONFIG_DIR / f"{name}.example.yaml")
    candidates.append(PACKAGED_CONFIG_DIR / f"{name}.example.yaml")
    # Installed wheels may not carry the repo config dir; fall back to CWD.
    candidates.append(Path.cwd() / "config" / f"{name}.example.yaml")
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def word_boundary_pattern(pattern: str) -> str:
    """Wrap a pattern in word boundaries where the edge characters are word chars.

    ``space`` becomes ``\\bspace\\b`` so it no longer matches ``workspace``.
    Boundaries are only added on edges that are alphanumeric/underscore, so
    patterns like ``e/acc`` or ``100x`` still behave sensibly.
    """
    p = pattern.strip()
    if not p:
        raise ValueError("empty pattern")
    left = r"\b" if (p[0].isalnum() or p[0] == "_") else ""
    # Optional plural suffixes and terminal groups still end on a word.
    end = p.removesuffix("?")
    right = r"\b" if end and (end[-1].isalnum() or end[-1] in "_)]") else ""
    return f"{left}(?:{p}){right}"


def compile_patterns(patterns: list[str]) -> re.Pattern[str] | None:
    parts = [word_boundary_pattern(p) for p in patterns if str(p).strip()]
    if not parts:
        return None
    return re.compile("|".join(parts), re.IGNORECASE)


@dataclass(frozen=True)
class PatternGroup:
    name: str
    weight: float
    patterns: tuple[str, ...]
    regex: re.Pattern[str] | None


@dataclass
class Config:
    interests: dict[str, Any]
    policy: dict[str, Any]
    pillars: list[PatternGroup] = field(default_factory=list)
    off_topic: list[PatternGroup] = field(default_factory=list)
    archetype_priority: list[str] = field(default_factory=list)
    archetype_patterns: dict[str, re.Pattern[str]] = field(default_factory=dict)
    interests_path: Path | None = None
    policy_path: Path | None = None
    resolved_config_dir: Path | None = None

    @property
    def example_files(self) -> list[str]:
        return [
            name
            for name, path in (("interests", self.interests_path), ("policy", self.policy_path))
            if path is None or path.name.endswith(".example.yaml")
        ]

    def policy_get(self, *keys: str, default: Any = None) -> Any:
        cur: Any = self.policy
        for key in keys:
            if not isinstance(cur, dict) or key not in cur:
                return default
            cur = cur[key]
        return cur


def _build_groups(raw: dict[str, Any]) -> list[PatternGroup]:
    groups: list[PatternGroup] = []
    for name, spec in (raw or {}).items():
        if isinstance(spec, list):
            weight, patterns = 1.0, [str(p) for p in spec]
        elif isinstance(spec, dict):
            weight = float(spec.get("weight", 1.0))
            patterns = [str(p) for p in (spec.get("patterns") or [])]
        else:
            continue
        groups.append(PatternGroup(name, weight, tuple(patterns), compile_patterns(patterns)))
    return groups


def load_config(
    cfg_dir: str | os.PathLike[str] | None = None,
    *,
    data_override: str | os.PathLike[str] | None = None,
) -> Config:
    """Load interests and policy YAML, merging defaults and compiling regexes."""
    resolved = config_dir(cfg_dir, data_override=data_override)
    interests_path = _find_config("interests", resolved)
    policy_path = _find_config("policy", resolved)
    interests = _deep_merge(DEFAULT_INTERESTS, _load_yaml(interests_path) if interests_path else {})
    policy = _deep_merge(DEFAULT_POLICY, _load_yaml(policy_path) if policy_path else {})

    arch_raw = interests.get("archetypes") or {}
    priority = [str(a) for a in arch_raw.get("priority", [])]
    arch_patterns: dict[str, re.Pattern[str]] = {}
    for name, pats in arch_raw.items():
        if name == "priority" or not isinstance(pats, list):
            continue
        compiled = compile_patterns([str(p) for p in pats])
        if compiled is not None:
            arch_patterns[name] = compiled
            if name not in priority:
                priority.append(name)

    return Config(
        interests=interests,
        policy=policy,
        pillars=_build_groups(interests.get("pillars") or {}),
        off_topic=_build_groups(interests.get("off_topic") or {}),
        archetype_priority=priority,
        archetype_patterns=arch_patterns,
        interests_path=interests_path,
        policy_path=policy_path,
        resolved_config_dir=resolved,
    )
