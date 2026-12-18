# x-followscore

[![Project status: beta](https://img.shields.io/badge/project%20status-beta-yellow.svg)](https://github.com/lispmeister/x-followscore)
[![CI](https://github.com/lispmeister/x-followscore/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/lispmeister/x-followscore/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-0.2.0-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Changelog](https://img.shields.io/badge/changelog-Keep%20a%20Changelog-orange)](CHANGELOG.md)

Post-first, four-axis X following triage and scoring engine.

`followscore` is an offline Python CLI and library built for humans and AI agents (Grok Bot, Claude, ChatGPT). It ingests exported X and Readwise snapshots into a single local SQLite store, scores accounts primarily from what they actually post and how you engage with them, and outputs structured triage batches (**Protect**, **Likely keep**, **Ask**, **Likely cut**). It never calls external APIs or modifies who you follow.

**Why post-first?** Account bios are noisy, stale, or minimal: they are often empty, jokey, or outdated, and a promising bio can belong to an account that mostly posts noise. Reading an account's recent posts instead dramatically improves scoring accuracy and prevents false cuts on low-bio, high-signal accounts. `followscore` therefore weights post evidence four times as heavily as bio evidence (`post_weight: 1.0` vs `bio_weight: 0.25`), and the workflow below pulls recent posts for uncertain accounts before they are judged.

For an agent-ready operational playbook, see [`SKILL.md`](SKILL.md). For contributor/agent rules and policy invariants, see [`AGENTS.md`](AGENTS.md).

## Install

```bash
pip install -e ".[dev]"
```

Python 3.11+ with only `numpy` and `pyyaml` at runtime.

## Quick start (one environment variable)

Keep all private data and private config **outside** the repository:

```bash
export FOLLOWSCORE_DATA_DIR=~/followscore-data
followscore init
```

`followscore init` creates `$FOLLOWSCORE_DATA_DIR/config/interests.yaml` and `$FOLLOWSCORE_DATA_DIR/config/policy.yaml`, which are **auto-discovered** automatically (you can still override with `FOLLOWSCORE_CONFIG_DIR` or `--config-dir`).

```bash
# 1. Ingest exports (either auto-detected from a folder or via explicit flags)
followscore ingest --raw-dir "$FOLLOWSCORE_DATA_DIR/raw"
# or explicitly:
followscore ingest \
  --following following.jsonl \
  --likes likes.json \
  --bookmarks bookmarks.json \
  --posts my_posts.json \
  --account-posts timeline_posts.json

# 2. Preflight check
followscore doctor --json

# 3. Train (once you have enough keep/cut labels) and score (works day-one in cold-start mode)
followscore train --json
followscore score --json

# 4. Post-first loop: find uncertain / Likely cut accounts that lack post evidence,
#    fetch their recent posts (e.g. via your agent's X connector), ingest, and re-score.
#    Repeat until needs-posts has nothing left. Don't judge or cut from bios alone.
followscore needs-posts --limit 30 --json
followscore ingest --account-posts "$FOLLOWSCORE_DATA_DIR/raw/account_posts.json"
followscore score --json

# 5. Judge in-session (the judge sees recent posts), triage, log decisions, and report
followscore judge-export --bucket Ask --limit 30 --format prompt
followscore judge-import judge_output.json --json
followscore next-batch --limit 20 --json
followscore decide --keep @example_builder --cut @example_noise --known @example_friend
followscore report --out "$FOLLOWSCORE_DATA_DIR/reports"
```

**The post-first loop:** `needs-posts` -> fetch recent posts -> `ingest --account-posts` -> `score`. Run it before judging or recommending cuts on any borderline, **Ask**, or **Likely cut** account that has little or no cached post history. A score based on the bio alone is only a provisional guess.

## Scoring Policy & Default Weights

All defaults below live in `followscore.config.DEFAULT_POLICY` and `config/policy.example.yaml`. Override any of them in your private `policy.yaml`.

### 1. Signal Hierarchy (Post-First)

- **Authored / observed posts are the primary content signal** (`post_weight: 1.0`): topic pillars and off-topic flags are scored from an account's cached posts in `account_posts` (automatically captured from likes, bookmarks, referenced posts, and `--account-posts` timelines).
- **Account bios are a weak fallback/prior** (`bio_weight: 0.25`): bios are often cryptic, ironic, outdated, or empty, and sometimes describe an account that posts mostly off-topic noise, so bio-only matches carry one-quarter the weight of post evidence. Never treat a bio-only score as final for borderline, **Ask**, or **Likely cut** accounts.
- **Direct engagement is a strong personal signal**: any post from an account that you **liked, reposted, replied to, quoted, or exchanged DMs with** (`strong_kinds: [like, repost, reply, quote, dm]`) places the account in strong affinity (**A2**).
- **Post lookup before deciding**: when an account lands in **Ask** or **Likely cut** with fewer than 3 cached posts, run `followscore needs-posts`, fetch its recent posts (e.g. via your agent's X connector), re-ingest them with `ingest --account-posts`, and re-score before judging or deciding. Make sure the judge sees those recent posts rather than the bio alone.
- **Zero label leakage**: past `keep` / `cut` decisions are strictly training labels and few-shot calibration examples for the judge—they never mutate model input features such as `affinity_a2`, and they never force a bucket.

### 2. Four Axes & Affinity Tiers

| Axis | Signals & Default Parameters |
|---|---|
| **Topic pillars** | Multi-label word-boundary regexes from `interests.yaml`, weighted `post_weight: 1.0` vs `bio_weight: 0.25` |
| **Account archetype** | `builder_researcher`, `founder_operator`, `domain_analyst`, `curator_commentator`, `company_brand`, `media_aggregator`, `dormant`, `unknown` |
| **Personal affinity** | **A2 (strong):** `strong_saves: 5`+ deduplicated Readwise saves OR any `strong_kinds` (`like`, `repost`, `reply`, `quote`, `dm`). **A1 (moderate):** `moderate_saves: 1`–4 saves OR `bookmark` / `mention`. **A0:** none. Plus optional `known_identity`. |
| **Feed cost** | `high_volume_posts_per_day: 20`, `repost_heavy_ratio: 0.7`, dormancy (`dormant_after_days: 365`), and off-topic flags. |

### 3. Bucket Rules & Thresholds

| Bucket | Rule |
|---|---|
| **Protect** | Signal-driven only: strong affinity (**A2**), an explicitly flagged `known_identity` (offline contact), or a judge `Protect` verdict with `confidence >= 0.80` (`protect_confidence: 0.80`). There are **no** explicit `never_touch` / `kept` hard overrides. Never suggested for unfollow. |

| **Likely keep** | On-pillar builder/founder/analyst (prominent `prominent_followers: 50000`, `A1`, post topic hit, or high model prob), post-verified on-pillar in cold-start, model `P(keep) >= 0.60` (`likely_keep_prob: 0.60`), or judge `Likely keep`. |
| **Likely cut** | **A0** affinity with low probability (`P(keep) <= 0.40`, `likely_cut_prob: 0.40`, or cold-start): off-topic, noise archetype off-pillar, dormant off-pillar, or off-pillar low-prob. |
| **Ask** | Everything uncertain; surfaced in batches of `ask_batch_size: 20` sorted closest to `P(keep) = 0.50`. |

There are no explicit protection overrides. Legacy `never_touch` lists and rows are ignored (`decide --never-touch` is deprecated and reports them as ignored). Past `keep` / `cut` decisions feed model training and the judge's few-shot calibration only; an account you once kept is protected again only if its signals (engagement, known identity, or the judge) say so.

### 4. Recency & Learned Model Defaults

- **Recency decay:** `engagement_half_life_days: 180`, `decision_half_life_days: 365`, `dormant_after_days: 365`.
- **Model:** Standardized, recency-weighted L2 logistic regression with stratified cross-validation (`l2: 1.0`, `folds: 5`, `seed: 7`).
- **Cold-start mode:** Below `min_labels_per_class: 10` keep/cut labels (or before `model.json` is trained), `followscore score` runs cleanly using post/bio heuristics, affinity tiers, and agent judge labels.

## Privacy

This repository contains **only** generic code, synthetic tests, and example configs. Never commit personal handles, user IDs, snapshots, CSVs, or SQLite databases.

## License

MIT — see [`LICENSE`](LICENSE).
