"""Verify README.md, AGENTS.md, and policy.example.yaml stay in sync with DEFAULT_POLICY."""

from __future__ import annotations

from pathlib import Path

import yaml

from followscore.config import DEFAULT_POLICY

ROOT = Path(__file__).resolve().parents[1]


def test_policy_example_files_match_default_policy() -> None:
    for rel in ("config/policy.example.yaml", "src/followscore/examples/policy.example.yaml"):
        loaded = yaml.safe_load((ROOT / rel).read_text(encoding="utf-8"))
        assert loaded == DEFAULT_POLICY, f"{rel} drifted from DEFAULT_POLICY"


def test_readme_and_agents_md_document_default_policy_values() -> None:
    sig = DEFAULT_POLICY["signals"]
    aff = DEFAULT_POLICY["affinity"]
    rec = DEFAULT_POLICY["recency"]
    fc = DEFAULT_POLICY["feed_cost"]
    mod = DEFAULT_POLICY["model"]
    bkt = DEFAULT_POLICY["buckets"]
    prom = DEFAULT_POLICY["prominence"]

    expected_tokens = [
        f"post_weight: {sig['post_weight']}",
        f"bio_weight: {sig['bio_weight']}",
        f"strong_saves: {aff['strong_saves']}",
        f"moderate_saves: {aff['moderate_saves']}",
        f"strong_kinds: [{', '.join(aff['strong_kinds'])}]",
        f"engagement_half_life_days: {rec['engagement_half_life_days']}",
        f"decision_half_life_days: {rec['decision_half_life_days']}",
        f"dormant_after_days: {rec['dormant_after_days']}",
        f"high_volume_posts_per_day: {fc['high_volume_posts_per_day']}",
        f"repost_heavy_ratio: {fc['repost_heavy_ratio']}",
        f"l2: {mod['l2']}",
        f"folds: {mod['folds']}",
        f"seed: {mod['seed']}",
        f"min_labels_per_class: {mod['min_labels_per_class']}",
        f"likely_keep_prob: {bkt['likely_keep_prob']:.2f}",
        f"likely_cut_prob: {bkt['likely_cut_prob']:.2f}",
        f"protect_confidence: {bkt['protect_confidence']:.2f}",
        f"ask_batch_size: {bkt['ask_batch_size']}",
        f"prominent_followers: {prom['prominent_followers']}",
    ]

    for doc_name in ("README.md", "AGENTS.md"):
        text = (ROOT / doc_name).read_text(encoding="utf-8")
        missing = [tok for tok in expected_tokens if tok not in text]
        assert not missing, f"{doc_name} is missing synced policy values: {missing}"
