"""Configuration loading and private-directory resolution.

Private data and private configuration live *outside* the repository:

* ``FOLLOWSCORE_DATA_DIR``   - snapshots, exports, decision logs, SQLite store
* ``FOLLOWSCORE_CONFIG_DIR`` - your private ``interests.yaml`` / ``policy.yaml``

When no private config is found, the generic ``config/*.example.yaml`` files
shipped with the repository are used.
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
    "affinity": {
        "strong_saves": 5,
        "moderate_saves": 1,
        "strong_kinds": ["reply", "quote", "dm"],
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
    "model": {"l2": 1.0, "folds": 5, "seed": 7},
    "buckets": {"likely_keep_prob": 0.60, "likely_cut_prob": 0.40, "ask_batch_size": 20},
    "prominence": {"prominent_followers": 50000},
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


def config_dir(override: str | os.PathLike[str] | None = None) -> Path | None:
    """Resolve the private config directory, if one is configured."""
    if override:
        return Path(override).expanduser()
    env = os.environ.get("FOLLOWSCORE_CONFIG_DIR")
    return Path(env).expanduser() if env else None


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
    right = r"\b" if (p[-1].isalnum() or p[-1] == "_") else ""
    # A trailing '?' quantifier is not a word char, fine. Handle patterns that
    # already include boundaries gracefully.
    if p.startswith(r"\b"):
        left = ""
    if p.endswith(r"\b"):
        right = ""
    return f"{left}(?:{p}){right}"


def compile_group(patterns: list[str]) -> re.Pattern[str] | None:
    if not patterns:
        return None
    joined = "|".join(word_boundary_pattern(str(p)) for p in patterns)
    return re.compile(joined, re.IGNORECASE)


@dataclass
class TopicGroup:
    name: str
    weight: float
    patterns: list[str]
    regex: re.Pattern[str] | None = None


@dataclass
class Config:
    interests: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(DEFAULT_INTERESTS))
    policy: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(DEFAULT_POLICY))
    pillars: list[TopicGroup] = field(default_factory=list)
    off_topic: list[TopicGroup] = field(default_factory=list)
    archetype_patterns: dict[str, re.Pattern[str] | None] = field(default_factory=dict)
    archetype_priority: list[str] = field(default_factory=list)
    sources: dict[str, str] = field(default_factory=dict)

    def policy_get(self, section: str, key: str) -> Any:
        return self.policy.get(section, {}).get(key, DEFAULT_POLICY[section][key])


def _groups(raw: dict[str, Any] | None) -> list[TopicGroup]:
    groups: list[TopicGroup] = []
    for name, spec in (raw or {}).items():
        if isinstance(spec, list):
            spec = {"patterns": spec}
        patterns = [str(p) for p in (spec.get("patterns") or [])]
        groups.append(
            TopicGroup(
                name=str(name),
                weight=float(spec.get("weight", 1.0)),
                patterns=patterns,
                regex=compile_group(patterns),
            )
        )
    return groups


def load_config(
    cfg_dir: str | os.PathLike[str] | None = None,
    *,
    interests_path: str | os.PathLike[str] | None = None,
    policy_path: str | os.PathLike[str] | None = None,
) -> Config:
    """Load interests and policy configuration."""
    resolved = config_dir(cfg_dir)
    ipath = Path(interests_path) if interests_path else _find_config("interests", resolved)
    ppath = Path(policy_path) if policy_path else _find_config("policy", resolved)
    interests = _deep_merge(DEFAULT_INTERESTS, _load_yaml(ipath) if ipath else {})
    policy = _deep_merge(DEFAULT_POLICY, _load_yaml(ppath) if ppath else {})
    cfg = Config(interests=interests, policy=policy)
    cfg.pillars = _groups(interests.get("pillars"))
    cfg.off_topic = _groups(interests.get("off_topic"))
    arche = interests.get("archetypes") or {}
    priority = list(arche.get("priority") or [k for k in arche if k != "priority"])
    cfg.archetype_priority = [str(p) for p in priority]
    for name in cfg.archetype_priority:
        cfg.archetype_patterns[name] = compile_group([str(p) for p in arche.get(name) or []])
    cfg.sources = {
        "interests": str(ipath) if ipath else "defaults",
        "policy": str(ppath) if ppath else "defaults",
    }
    return cfg
