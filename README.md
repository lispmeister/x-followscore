# x-followscore

[![Project status: beta](https://img.shields.io/badge/project%20status-beta-yellow.svg)](https://github.com/lispmeister/x-followscore)
[![CI](https://github.com/lispmeister/x-followscore/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/lispmeister/x-followscore/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-0.3.1-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Changelog](https://img.shields.io/badge/changelog-Keep%20a%20Changelog-orange)](CHANGELOG.md)

Post-first, four-axis X following triage and scoring engine.

`followscore` is an offline Python CLI and library built for humans and AI agents (Grok Bot, Claude, ChatGPT). It ingests exported X and Readwise snapshots into a single local SQLite store, scores accounts primarily from what they actually post and how you engage with them, and outputs structured triage batches (**Protect**, **Likely keep**, **Ask**, **Likely cut**). It never calls external APIs or modifies who you follow.

**Why post-first?** Account bios are noisy, stale, or minimal: they are often empty, jokey, or outdated, and a promising bio can belong to an account that mostly posts noise. Reading an account's recent posts instead dramatically improves scoring accuracy and prevents false cuts on low-bio, high-signal accounts. `followscore` therefore weights post evidence four times as heavily as bio evidence (`post_weight: 1.0` vs `bio_weight: 0.25`), and the workflow below pulls recent posts for uncertain accounts before they are judged.

For an agent-ready operational playbook, see [`SKILL.md`](SKILL.md). For contributor/agent rules and policy invariants, see [`AGENTS.md`](AGENTS.md).

## Scoring criteria at a glance

Every criterion that decides an account's bucket, in the order `score` applies them:

1. **Protect: known identity.** An account explicitly flagged `known_identity` (someone you know personally) is **Protect**.
2. **Protect: strong affinity (A2).** `strong_saves: 5` or more deduplicated Readwise saves, or any engagement in `strong_kinds: [like, repost, reply, quote, dm]`, is **Protect**.
3. **Locked/private accounts are a strong signal to unfollow** (`protected_account_cut: true`, default on). An account whose X profile is protected (locked/private), whether it always was or switched later, goes to **Likely cut** with the reason `account is private/protected (locked account)`, unless rule 1 or 2 applies. A newer following snapshot that shows `protected: true` updates the stored profile and triggers this rule on the next `score`.
4. **Judge Protect.** A judge `Protect` verdict with confidence >= `protect_confidence: 0.80` is **Protect**.
5. **Judge cut.** A judge `Likely cut` verdict with confidence >= `judge_cut_confidence: 0.60`, made after reading recent posts, is **Likely cut**, whatever the model probability. A lower-confidence judge `Likely cut` never leaves the account in **Likely keep** (it becomes **Ask** at most).
6. **Likely keep.** On-pillar builders/founders/analysts, post-verified on-pillar accounts in cold-start, model `P(keep) >= 0.60` (`likely_keep_prob: 0.60`), or a judge `Likely keep` verdict with confidence >= `judge_cut_confidence: 0.60`.
7. **Likely cut.** A0 affinity with low probability (`P(keep) <= 0.40`, `likely_cut_prob: 0.40`, or cold-start): off-topic, off-pillar noise archetype, dormant off-pillar, or off-pillar low probability. A judge `Likely keep` verdict that disagrees is surfaced as **Ask**.
8. **Ask.** Everything else.

**What the model learns from posts.** Posts are scored by what they say, never by how many happen to be cached or where they were captured:

- Post topic and off-topic signals are averaged per post, and post topic relevance is the share of cached posts that hit a pillar (`post_topic_rate`).
- The model does **not** use cached post counts, whether posts are cached at all, the number of pillars hit across all posts, or feed cost (whose repost/reply share depends on the capture source). Fetching recent posts with `needs-posts` / `--account-posts` therefore cannot raise `P(keep)` just because more posts are now cached.
- Other model inputs: topic pillars and off-topic flags (posts weighted `post_weight: 1.0`, bio `bio_weight: 0.25`), archetype, affinity tier, Readwise saves, engagement and save recency, followers, dormancy (`dormant_after_days: 365`), and missing bio.
- Feed cost (`high_volume_posts_per_day: 20`, `repost_heavy_ratio: 0.7`, dormancy, off-topic flags) is still reported for review.
- After upgrading, run `uv run followscore train` once `doctor --json` shows `ready_to_train: true`. Older models without training counts and models with a different feature set use cold-start mode until retrained.

Past `keep` / `cut` decisions are training labels and judge few-shot examples only; they never override a bucket.

## Install

Requires Python 3.11+; runtime dependencies are only `numpy` and `pyyaml`. The recommended install and deployment path uses [`uv`](https://docs.astral.sh/uv/), which creates an isolated `.venv` and installs the exact dependency versions pinned in the committed `uv.lock` (and downloads a suitable Python if the host lacks one).

```bash
git clone https://github.com/lispmeister/x-followscore.git
cd x-followscore
uv sync                      # creates .venv with the locked runtime dependencies
uv run followscore --version
```

Run commands with `uv run followscore ...` so they always use the isolated `.venv`, or activate it (`source .venv/bin/activate`) and call `followscore` directly. For development (tests and linting), add the `dev` extra:

```bash
uv sync --extra dev          # adds pytest and ruff from uv.lock
uv run ruff check .
uv run pytest -v
```

The test suite includes small synthetic workloads. To measure import and scoring for 4,000 accounts and 20,000 posts, plus queue budget checks with 50,000 archived events, run `FOLLOWSCORE_BENCHMARK=1 uv run pytest -qs tests/test_scale.py`. Timings are informational. The tests check bucket counts and bound the database work per budget check.

To put the `followscore` command on your `PATH` in its own isolated tool environment:

```bash
uv tool install .                                         # from a checkout
uv tool install git+https://github.com/lispmeister/x-followscore   # without cloning
```

Fallback without `uv` (standard `venv` + `pip`):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .             # add ".[dev]" for pytest and ruff
```

## Quick start (one environment variable)

Keep all private data and private config **outside** the repository. Run each command from the checkout with `uv run followscore ...` as shown, so it uses the isolated `.venv`. If you activated the `.venv` or installed the CLI with `uv tool install`, you can drop the `uv run` prefix.

```bash
export FOLLOWSCORE_DATA_DIR=~/followscore-data
uv run followscore init
```

`followscore init` creates `$FOLLOWSCORE_DATA_DIR/config/interests.yaml` and `$FOLLOWSCORE_DATA_DIR/config/policy.yaml`, which are **auto-discovered** automatically (you can still override with `FOLLOWSCORE_CONFIG_DIR` or `--config-dir`).

```bash
# 1. Ingest exports (either auto-detected from a folder or via explicit flags)
uv run followscore ingest --raw-dir "$FOLLOWSCORE_DATA_DIR/raw"
# or explicitly:
uv run followscore ingest \
  --following "$FOLLOWSCORE_DATA_DIR/raw/following.jsonl" \
  --likes "$FOLLOWSCORE_DATA_DIR/raw/likes.json" \
  --bookmarks "$FOLLOWSCORE_DATA_DIR/raw/bookmarks.json" \
  --posts "$FOLLOWSCORE_DATA_DIR/raw/my_posts.json" \
  --account-posts "$FOLLOWSCORE_DATA_DIR/raw/timeline_posts.json"

# 2. Preflight check
uv run followscore doctor --json

# 3. Train (once you have enough keep/cut labels) and score (works day-one in cold-start mode)
uv run followscore train --json
uv run followscore score --json

# 4. Post-first loop: find uncertain / Likely cut accounts that lack post evidence,
#    fetch their recent posts (e.g. via your agent's X connector), ingest, and re-score.
#    Repeat until needs-posts has nothing left. Don't judge or cut from bios alone.
uv run followscore needs-posts --limit 30 --json
uv run followscore ingest --account-posts "$FOLLOWSCORE_DATA_DIR/raw/account_posts.json"
uv run followscore score --json

# 5. Judge in-session (the judge sees recent posts), triage, log decisions, and report
uv run followscore judge-export --bucket Ask --limit 30 --format prompt
uv run followscore judge-import "$FOLLOWSCORE_DATA_DIR/judge_output.json" --json
uv run followscore score --json
uv run followscore next-batch --limit 20 --json
uv run followscore decide --keep @example_builder --cut @example_noise --known @example_friend
uv run followscore score --json  # refresh after changing known identities
uv run followscore report --out "$FOLLOWSCORE_DATA_DIR/reports"
```

**The post-first loop:** `needs-posts` -> fetch recent posts -> `ingest --account-posts` -> `score`. Run it before judging or recommending cuts on any borderline, **Ask**, or **Likely cut** account that has little or no cached post history. A score based on the bio alone is only a provisional guess.

### Reviewing results

- **Provisional evidence.** Ask and Likely cut accounts with fewer than three cached posts carry `needs_posts: true`. This includes locked accounts. They appear separately in Markdown and last in `next-batch` for lookup. They do not count toward confident cuts, backfill, or projected reductions. Leave them unresolved if posts cannot be retrieved.
- **Judge input.** Export requires a scored run and at least three cached post texts per target. It excludes targets from calibration examples. Copy each exported `user_id` and `evidence_id` into the verdict. Supply confidence as a finite JSON number between 0 and 1. Use `judge-import --run-id "$RUN_ID"` for delayed replies. The importer checks exported targets for that run and reports unresolved identities. Check the `unresolved` list before continuing.
- **Changed evidence.** Each verdict applies to the specific account and up to five post excerpts the judge saw. If the excerpts change, `score` skips the old verdict and counts it in `stale_judge_labels`. Export those accounts again for a fresh judgment. The same checks apply to `score --judge-labels`.
- **Mock runs.** Use `report` to inspect mock results. JSON, CSV and Markdown identify mock runs. `next-batch` and `judge-export` default to the latest real score and reject explicit mock runs.
- **Review progress.** `next-batch` skips accounts already reviewed in this run. Use `--include-reviewed` to see them again. A new score starts a fresh review. After ingesting data, importing judge labels, or adding known identities, rescore before requesting the next batch.
- **Training.** Only explicit keep and cut decisions, including `approved_cut`, supply labels. Imported `suggested` rows are skipped. The model can be fitted experimentally with two examples per class. Both its training counts and current label counts must meet `min_labels_per_class: 10` before activation. `doctor` distinguishes training readiness from active scoring mode.
- **History.** Each score uses a unique run ID. Explicit `--run-id` values must be new. `report --run-id` restores the saved plan, mode and model metrics. Older runs without this metadata report it as unavailable.

### Upgrading an existing store

Back up the private data directory before first use. Opening an older store automatically upgrades it to schema version 6 in one transaction. If an upgrade is interrupted, reopen the store to retry. Newer schemas are rejected. Existing reservations keep their expiry.

The upgrade binds handle-only events, decisions and saves to unique account IDs. It merges duplicate records of the same event while preserving distinct recipients. Ambiguous handles stay unresolved. Check original IDs when handles changed owners. Old databases kept only the merged lock state, so the exact history of lock changes may be unavailable.

Run `followscore train` when you have enough confirmed labels, then run `followscore score` before reviewing. Older models and models trained with different feature definitions trigger cold-start scoring until retrained. Historical reports remain readable. Export and judge accounts again to replace earlier verdicts that lack an evidence ID.

Re-ingest the original exports to recover dropped recipients, missing known identities and unresolved references. Import complete following snapshots, including all pages. Use an explicit JSON `[]` for a genuinely empty list. A failed CLI ingest rolls back all files in that invocation. Library callers should use `with Store(path) as store` or commit successful writes explicitly.

Older versions stored some suggestions as approved cuts and could save mock verdicts or misattribute engagement. The database alone cannot reliably distinguish these from valid history. Check older labels against the original exports before retraining. If necessary, reconstruct scoring data in a separate private directory and preserve the original queue and execution history. Recheck pending approvals against current IDs before use.

## Scoring Policy & Default Weights

All defaults below live in `followscore.config.DEFAULT_POLICY` and `config/policy.example.yaml`. Override any of them in your private `policy.yaml`. An explicit `strong_kinds: []` treats every engagement as weak. The Readwise save thresholds still apply.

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
| **Likely keep** | On-pillar builder/founder/analyst (prominent `prominent_followers: 50000`, `A1`, post topic hit, or high model prob), post-verified on-pillar in cold-start, model `P(keep) >= 0.60` (`likely_keep_prob: 0.60`), or judge `Likely keep` with confidence >= `judge_cut_confidence: 0.60`. Never when the judge suggests `Likely cut`. |
| **Likely cut** | **A0** affinity with low probability (`P(keep) <= 0.40`, `likely_cut_prob: 0.40`, or cold-start): off-topic, noise archetype off-pillar, dormant off-pillar, or off-pillar low-prob. |
| **Ask** | Everything uncertain; surfaced in batches of `ask_batch_size: 20` sorted closest to `P(keep) = 0.50`. |

There are no explicit protection overrides. Legacy `never_touch` lists and rows are ignored (`decide --never-touch` is deprecated and reports them as ignored). Past `keep` / `cut` decisions feed model training and the judge's few-shot calibration only; an account you once kept is protected again only if its signals (engagement, known identity, or the judge) say so.

### 4. Recency & Learned Model Defaults

- **Recency decay:** `engagement_half_life_days: 180`, `decision_half_life_days: 365`, `dormant_after_days: 365`.
- **Model:** Standardized, recency-weighted L2 logistic regression with stratified cross-validation (`l2: 1.0`, `folds: 5`, `seed: 7`).
- **Cold-start mode:** Below `min_labels_per_class: 10` keep/cut labels (or before `model.json` is trained), `followscore score` runs cleanly using post/bio heuristics, affinity tiers, and agent judge labels.

## Safe Unfollow Execution & Rate-Limit Queue

`followscore` stays **100% offline**: it never drives a browser, never calls X, and stores no X credentials or cookies. The `followscore queue` commands keep deterministic SQLite state (an approved unfollow queue plus a log of executed unfollows and rate-limit events) and do the rolling-window rate-limit math, so any agent (Grok Bot, Claude Code, Codex) or a human can drain an approved list safely across several paced rounds.

### Queue commands

```bash
# 1. After the user approves a list, enqueue exactly those accounts (handles or user ids)
uv run followscore queue add @example_noise @example_dormant --note "approved batch" --json
uv run followscore queue add --from-file "$FOLLOWSCORE_DATA_DIR/approved.txt" --json

# 2. Check the budget before each round
uv run followscore queue status --json

# 3. Get the accounts allowed right now (at most min(limit, allowed_now))
uv run followscore queue next --limit 30 --json

# 4. Set USER_ID and RESERVATION_ID from the account and batch returned by queue next.
#    After each confirmed unfollow in the browser, mark it done.
#    By default this also logs a cut decision. Add --no-decide to skip it.
uv run followscore queue done "$USER_ID" --reservation-id "$RESERVATION_ID" --json

# If X rate-limits, shows an error toast, or asks for a challenge: record it and stop
uv run followscore queue rate-limit --detail "rate limit toast" --json

# Cancel pending items (for example accounts the user decided to keep)
uv run followscore queue remove @example_dormant --json

# Inspect the queue
uv run followscore queue list --status pending --json    # pending | done | skipped | removed | all
```

- `queue status` reports `pending`, `done`, unfollows in the last 15 and 60 minutes, `allowed_now`, `backoff_active`, and `next_available_at` when throttled or backed off.
- `queue next` atomically reserves up to `min(limit, allowed_now)` targets and their rolling-window slots for **15 minutes**. Its `allowed_now` is the allowance before this batch. Another call excludes reserved accounts and subtracts those slots. `queue status` reports the outstanding `reserved` count. Use `queue list` for a read-only inspection.
- Use the numeric `user_id` from `queue next` to complete a reserved account. Pass the batch's `reservation_id` to `queue done --reservation-id`. It is required once an account has been reserved more than once. After cancellation and reapproval, request a new reservation. Complete targets from different batches separately. A mismatched reservation ID rolls back the entire completion command.
- Finish before `reserved_until`. After expiry, discard unfinished work and request a new batch. `queue done` replaces a reservation with an event. `queue remove` releases it. If logging fails after a confirmed browser action, stop and reconcile by account ID. The original reservation ID can still log a confirmed action after expiry until it is replaced. If it was replaced, check `queue list --json` and coordinate with the current worker before reconciling. Never repeat a confirmed browser action.
- Approvals follow account IDs across renames. Use `@` for an all-digit handle and bare digits for an ID. A CSV can contain a handle or ID column, or both if verified against the same account. Each target cell represents one identifier. Handle-only entries without a resolved ID, ambiguous profiles and accounts missing from the current snapshot are held out of dispatch. Verify the current profile and approval before re-adding by ID.
- Only enqueue accounts the user has explicitly approved. Enqueueing is not approval by itself.

### Pacing defaults (`execution` in `policy.yaml`)

| Setting | Default | Meaning |
|---|---|---|
| `max_per_15m` | `max_per_15m: 38` | At most 38 unfollows in any rolling 15 minutes |
| `max_per_hour` | `max_per_hour: 100` | At most 100 unfollows in any rolling 60 minutes (the pace target is at least 100 per hour, never more) |
| `rate_limit_backoff_minutes` | `rate_limit_backoff_minutes: 180` | After `queue rate-limit`, `allowed_now` stays 0 for 3 hours |
| `min_delay_seconds` | `min_delay_seconds: 4` | Lower bound of the randomized delay between unfollows |
| `max_delay_seconds` | `max_delay_seconds: 12` | Upper bound of the randomized delay between unfollows |

### Browser-only execution principles

1. **Browser UI only.** Unfollow through the normal x.com web interface while signed in as the user. Never use X's internal API, undocumented endpoints, or copied session cookies or tokens.
2. **Work from the Following list.** Unfollow directly from `x.com/<your-handle>/following` instead of loading each profile, which cuts page loads.
3. **Look human.** Use randomized delays between `min_delay_seconds: 4` and `max_delay_seconds: 12`, vary round sizes and start times, and never run a perfectly regular pattern. Draining an agreed list is not time-sensitive.
4. **Honor the log.** Before every round run `queue next`; never exceed `allowed_now`. After each confirmed unfollow run `queue done`.
5. **Stop and back off on any limit.** If X rate-limits, shows an error or warning toast, or presents a challenge, stop immediately, run `followscore queue rate-limit`, tell the user, and wait until `next_available_at` (default `rate_limit_backoff_minutes: 180`, 3 hours).
6. **Approval gate.** Never unfollow an account the user has not explicitly approved.

## Setting Up & Authorizing Grok Bot

How to let Grok Bot run the end-to-end workflow safely:

**Install with `uv` first.** Grok Bot clones the repo on its computer and runs `uv sync` there, then invokes the CLI as `uv run followscore ...` from the checkout, so it uses the isolated `.venv` pinned by `uv.lock`. `uv` can be installed with `curl -LsSf https://astral.sh/uv/install.sh | sh` if missing.
1. **Read-only X access for post lookups and snapshots.** Use Grok Bot's built-in public X reads, or connect the X connector, so it can fetch following snapshots and recent posts for the post-first loop (`needs-posts` -> fetch recent posts -> `ingest --account-posts` -> `score`). Read access alone never changes who you follow.
2. **One-time `x.com` sign-in in Grok Bot's persistent desktop browser.** When unfollows are approved, Grok Bot hands you its browser; you complete the x.com login and any 2FA once. The session persists, so afterwards Grok Bot can click **Unfollow** on `x.com/<your-handle>/following` as you. It never asks for, copies, or stores your password, cookies, or tokens.
3. **Explicit approval gate.** Grok Bot proposes scored batches (with post-based reasons) and only runs `followscore queue add` and browser unfollows after you approve that specific list. You can remove accounts from the proposal or from the queue (`queue remove`) at any time.
4. **Optional scheduled routines.** You can set up a recurring Grok Bot routine that drains remaining queued rounds after cooldowns (`queue next` -> browser unfollow -> `queue done`) or runs periodic rescores. Routines only ever drain accounts you already approved, and they follow the same pacing and backoff rules.

## Privacy

This repository contains **only** generic code, synthetic tests, and example configs. Never commit personal handles, user IDs, snapshots, CSVs, or SQLite databases. Git and CI exclude JSON and JSONL exports. Always keep private files outside the checkout.

## License

MIT — see [`LICENSE`](LICENSE).
