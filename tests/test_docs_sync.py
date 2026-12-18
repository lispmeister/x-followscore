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


def test_scoring_criteria_documented_up_front_in_readme_and_agents() -> None:
    bkt = DEFAULT_POLICY["buckets"]
    tokens = [
        f"protected_account_cut: {str(DEFAULT_POLICY['protected_account_cut']).lower()}",
        f"judge_cut_confidence: {bkt['judge_cut_confidence']:.2f}",
        "account is private/protected",
        "post_topic_rate",
        "strong signal to unfollow",
    ]
    for doc_name, heading in (
        ("README.md", "## Scoring criteria at a glance"),
        ("AGENTS.md", "## Scoring Criteria (stated up front)"),
    ):
        text = (ROOT / doc_name).read_text(encoding="utf-8")
        assert heading in text, f"{doc_name} lacks the up-front scoring criteria section"
        # up front: before the detailed policy sections
        assert text.index(heading) < len(text) // 2, f"{doc_name}: criteria section is not up front"
        missing = [t for t in tokens if t not in text]
        assert not missing, f"{doc_name} is missing scoring criteria: {missing}"


def test_readme_and_agents_md_document_execution_defaults() -> None:
    ex = DEFAULT_POLICY["execution"]
    tokens = [f"{key}: {value}" for key, value in ex.items()]
    for doc_name, heading in (
        ("README.md", "## Safe Unfollow Execution & Rate-Limit Queue"),
        ("AGENTS.md", "## Safe Unfollow Execution & Queue Invariant"),
    ):
        text = (ROOT / doc_name).read_text(encoding="utf-8")
        assert heading in text, f"{doc_name} lacks the unfollow execution section"
        missing = [tok for tok in tokens if tok not in text]
        assert not missing, f"{doc_name} is missing execution defaults: {missing}"
        assert "followscore queue" in text


def test_readme_documents_grok_bot_setup() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "## Setting Up & Authorizing Grok Bot" in text
