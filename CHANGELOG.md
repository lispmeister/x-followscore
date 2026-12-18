# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Documentation

- `AGENTS.md` and `README.md` now put post-first scoring up front: bios are a
  weak fallback, and the `needs-posts` -> fetch recent posts ->
  `ingest --account-posts` -> `score` loop runs before judging or cutting
  uncertain accounts.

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
