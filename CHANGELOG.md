# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Schema 7 freezes decision evidence and distinguishes recorded choices from reconstructed history.
- `audit` and `evaluate` inspect read-only copies. `rebuild` creates a private candidate from
  the original database and optional archived exports. `review-sample` hides model predictions.
- Four model variants, nested probability calibration, chronological evaluation and
  fold-local Brier baselines. Uninformative fits stay out of scoring.
- Descriptive timeline statistics and evidence-matched judge diagnostics.

### Fixed

- Replaying handle-only engagements after resolving an ID no longer creates duplicate
  recipients or transfers a recorded event to a later owner of the handle.
- Queue completion rejects stale reservation IDs. Pass the ID from `queue next` to
  `queue done --reservation-id` when a reservation is reissued. Budget checks use
  an index to skip archived events.
- Schema version 7 upgrades run in a single transaction, repair duplicate engagements
  and preserve active reservations. This release refuses to modify newer schemas.
- Reserved completions require numeric account IDs. Queue status uses a consistent
  snapshot and maintained counts. Invalid policies and dates cannot hide active limits.
- Imports retain per-field profile history, bind decisions and saves across renames,
  and repair weak author matches when a timeline supplies an explicit account ID.
  The final confirmed label wins for corrections with the same timestamp.
- Judge exports require three post texts. Verdicts track the exported account and
  post excerpts. Mock and legacy runs stay out of actionable review.
- Model files are validated and replaced atomically. Changes to feature definitions
  trigger cold-start scoring until retraining.
- Queue approvals keep account IDs across handle changes and parse complete CSV records.
  Concurrent callers reserve distinct accounts and capacity for 15 minutes. Completion
  logs, decisions and status changes commit together.
- Imports preserve multiple engagement recipients, respect following snapshot identity,
  reject incomplete snapshots and resolve referenced authors across export files.
  Known identities support JSONL. Unconfirmed suggestions no longer supply training labels.
- Scoring checks training and current label counts. Cross-validation uses recency weights.
  Historical reports retain run metadata. Provisional cuts stay out of projections.
- Judge confidence is validated, mock labels stay local to their run and targets are
  excluded from calibration examples. Review progress is tracked per run.
- Fixed configuration fallback reporting, optional word endings and empty strong engagement
  lists. Added JSON exports to the repository privacy checks.

### Upgrade

Back up private data before opening an existing store. The SQLite schema migrates
automatically. Re-import source exports to recover previously dropped events, verify
legacy labels and retrain when ready. See the README for migration limits.

## [0.3.1] - 2026-12-18

### Changed

- **Deployment and CI use `uv`:** committed `uv.lock`; `README.md`, `AGENTS.md`,
  and `SKILL.md` now make `uv sync` + `uv run followscore ...` (isolated `.venv`,
  pinned versions) the primary install path, with `uv tool install` as the
  one-command CLI option and `python -m venv` + `pip` kept as a fallback.
  GitHub Actions CI installs with `astral-sh/setup-uv` and
  `uv sync --frozen --extra dev`. Dev extras stay in
  `[project.optional-dependencies] dev`, so `pip install -e ".[dev]"` still works.

### Fixed

- **Copy-paste install instructions:** the command examples in the `README.md`
  quick start and queue sections and in `SKILL.md` (Steps 1-7) used a bare
  `followscore ...`, which fails with "command not found" after `uv sync`
  unless the `.venv` is activated. They now use `uv run followscore ...`, so
  every copied command works out of the box. `SKILL.md` Step 1 also shows the
  clone and `cd` steps for a fresh setup.

## [0.3.0] - 2026-12-18

### Added

- **Offline unfollow queue & rate-limit log:** `followscore queue add`
  (with `--from-file`), `queue list`, `queue status`, `queue next`,
  `queue done` (logs a `cut` decision unless `--no-decide`), `queue rate-limit`,
  and `queue remove`, backed by new `unfollow_queue` and `unfollow_events`
  SQLite tables and rolling 15-minute / 60-minute budget math. Purely offline:
  no browser automation, X API credentials, or cookies.
- `execution` policy defaults: `max_per_15m: 38`, `max_per_hour: 100`,
  `rate_limit_backoff_minutes: 180`, `min_delay_seconds: 4`,
  `max_delay_seconds: 12`.
- Documentation sync tests also check the `execution` defaults in
  `README.md` and `AGENTS.md`.
- **Locked/private accounts:** protected X accounts are a strong signal to
  unfollow and go to **Likely cut** with reason
  `account is private/protected (locked account)`, unless they have strong
  affinity (A2) or `known_identity` (`protected_account_cut: true`). A newer
  following snapshot that shows an account switched to protected updates the
  stored profile even if another ingest stamped a later observation time.
- `README.md` and `AGENTS.md` list every scoring criterion up front, in the
  order `score` applies them.

### Documentation

- `README.md`: new "Safe Unfollow Execution & Rate-Limit Queue" section
  (queue commands, pacing defaults, browser-only execution principles) and
  "Setting Up & Authorizing Grok Bot" section (read-only X access, one-time
  browser sign-in, explicit approval gate, optional scheduled routines).
- `AGENTS.md`: new "Safe Unfollow Execution & Queue Invariant" section.
- `SKILL.md`: queue drain workflow (`queue add` -> `queue next` -> browser
  unfollow -> `queue done` / `queue rate-limit`).
- `AGENTS.md` and `README.md` now put post-first scoring up front: bios are a
  weak fallback, and the `needs-posts` -> fetch recent posts ->
  `ingest --account-posts` -> `score` loop runs before judging or cutting
  uncertain accounts.

### Fixed

- **Post-cache bias:** fetching recent posts for uncertain accounts inflated
  `P(keep)` and pushed former **Likely cut** accounts into **Likely keep**.
  The model no longer uses cached post counts, post availability, the number
  of pillars hit across all cached posts, or feed cost (whose repost/reply
  share depends on the capture source). Post topic and off-topic signals are
  averaged per post, and post relevance is the share of posts that hit a
  pillar (`post_topic_rate`). Re-run `followscore train` after upgrading.
- **Judge cuts ignored:** a confident judge `Likely cut` is now **Likely cut**
  regardless of model probability, symmetric with judge `Likely keep`; a
  lower-confidence judge cut never leaves an account in **Likely keep**.

## [0.2.0] - 2026-12-18

v9.1: post-first scoring, signal-driven protection, agent-friendly CLI, CI, and policy documentation sync.

### Added

- **Post-first scoring:** authored and observed posts are the primary content
  signal (`post_weight: 1.0`); account bios are a weak fallback
  (`bio_weight: 0.25`).
- `account_posts` store and automatic capture of account posts from likes,
  bookmarks, and referenced posts, plus an `--account-posts` ingest option for
  timeline exports.
- `strong_kinds: [like, repost, reply, quote, dm]`: any post from an account
  that you liked, reposted, replied to, quoted, or exchanged DMs with counts as
  strong affinity (**A2**).
- Agent-oriented CLI commands: `needs-posts`, `judge-export`, `judge-import`,
  `decide`, `next-batch`, and `doctor`, with `--json` output.
- Cold-start mode: scoring works before enough keep/cut labels exist, using
  post/bio heuristics, affinity tiers, and judge labels.
- Single-environment-variable setup: `FOLLOWSCORE_DATA_DIR` config is
  auto-discovered.
- `AGENTS.md` (contributor/agent rules and policy invariants) and `SKILL.md`
  (agent playbook).
- Documentation sync tests that keep `README.md`, `AGENTS.md`, and the example
  policy files aligned with `DEFAULT_POLICY`.
- GitHub Actions CI workflow (`ruff`, `pytest` on Python 3.11–3.13, and a
  privacy guard checking for tracked data files).
- README badges (project status, CI, version, changelog, license, Python
  version) and this `CHANGELOG.md`.

### Changed

- **Protect is now signal-driven only.** Explicit `never_touch` and logged-`kept`
  protection overrides were removed. An account is protected only by strong
  affinity (**A2**), an explicitly flagged `known_identity`, or a judge `Protect`
  verdict with confidence at or above `protect_confidence` (`0.80`).
- Logged `keep` / `cut` decisions are used only as model training labels and
  few-shot calibration examples for the judge; they never force a bucket.
- Package version set to `0.2.0`.

### Deprecated

- Legacy `never_touch` lists, rows, and the `decide --never-touch` /
  `ingest --never-touch` flags are ignored and reported as ignored.

### Fixed

- Label leakage: past keep decisions no longer set the `affinity_a2` feature.
- JSONL reading no longer splits records on `U+2028` / `U+2029` characters
  inside text fields.
- Native export shapes using `likes`, `bookmarks`, and `refPosts` keys are
  accepted.

## [0.9.0] - 2026-12-18

Initial public release (v9): four-axis X following triage and scoring engine.

### Added

- Offline Python CLI and library that ingests exported X and Readwise snapshots
  into a local SQLite store keyed by user ID and sorts followed accounts into
  **Protect**, **Likely keep**, **Ask**, and **Likely cut**.
- Four scoring axes: topic pillars, account archetype, personal affinity, and
  feed cost.
- Standardized, recency-weighted L2 logistic regression with stratified
  cross-validation, plus an optional rubric-based LLM judge with few-shot
  examples.
- Generic example interest and policy configs; private data and config live
  outside the repository.
- Fixes over earlier prototypes: bios preserved on negative training rows,
  list- and dict-shaped `users` payloads, quote-post attribution, Readwise save
  deduplication and author resolution, tiered affinity without blanket
  popularity protection, word-boundary topic matching, and a stale live
  following-count guard.
