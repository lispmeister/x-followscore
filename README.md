# x-followscore

A four-axis engine for triaging the accounts you follow on X. It reads exported
snapshots and activity files, scores every account you currently follow, and
suggests which accounts to **Protect**, **Likely keep**, **Ask** about, or
**Likely cut**.

It only makes suggestions. It never calls X or Readwise and never follows,
unfollows, blocks, or posts anything.

## The four axes

| Axis | What it captures |
|---|---|
| **Topic pillar** | Multi-label topic scores from configurable word-boundary patterns (for example AI research, open-source systems, space, nuclear energy, synthetic fuels, philosophy, science). Off-topic flags such as promo accounts are scored separately. |
| **Account archetype** | builder/researcher, founder/operator, domain analyst, curator/commentator, company/brand, media/aggregator, dormant, or unknown. |
| **Personal affinity** | `A2` strong, `A1` moderate, `A0` none, plus an optional user-confirmed `known_identity` flag for people you know whose bios are cryptic. Readwise saves are counted as *deduplicated canonical sources* with tiered thresholds. |
| **Feed cost** | Posting volume, dormancy, and noise flags, used as a tiebreaker. |

A standardized, recency-weighted logistic model learns from your own keep/cut
history. An optional LLM judge applies a structured rubric with few-shot
examples from that history. The policy layer combines all of these signals
with your never-touch and keep overrides.

## What v9 fixes

- **Bios kept on negative training rows.** Profiles are merged across snapshots
  and every observed version is kept in `account_history`, so accounts you
  unfollowed keep the bio they had when you followed them.
- **Likes and bookmarks with list-shaped `users`.** `users` payloads are indexed
  whether they arrive as a list or as a dict keyed by id, so liked and
  bookmarked accounts are no longer dropped.
- **Quote-posts captured.** Quoted authors are resolved from `includes`, from
  the expanded URL of the quoted post, or from a post-to-author index built
  from likes, bookmarks, snapshots, and posts. Quotes that can't be attributed
  are counted as `quote_unresolved` instead of being guessed.
- **Readwise saves deduplicated and resolved.** Highlights, Reader docs, and DM
  saves of the same post or document count once. Authors are matched by handle,
  then by normalized display name, then by profile domain (only when the match
  is unique).
- **Tiered affinity, no blanket popularity protection.** One Readwise save is
  moderate affinity (`A1`), not protection. Strong affinity (`A2`) needs 5 or
  more deduplicated saves, a reply, quote, or DM from you, or a logged keep.
  Follower count is only a log-scaled feature and a tiebreaker.
- **Standardized model.** Features are z-scored on the training fold,
  evaluation uses stratified k-fold cross-validation with AUC, Brier score, and
  a calibration table, and feature weights are reported on a common scale.
- **Word-boundary topic matching.** `space` no longer matches `workspace`, and
  `energy` alone is not treated as nuclear.
- **Live following count from the latest snapshot.** A recorded live count is
  used only if it was fetched at or after the latest snapshot, so a stale count
  can't trigger extra backfill cuts. Protected accounts are never backfilled.

## Installation

Requires Python 3.11+. The only runtime dependencies are `numpy` and `pyyaml`.

```bash
git clone https://github.com/lispmeister/x-followscore
cd x-followscore
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

## Privacy model

This repository holds only code, tests with invented accounts, and generic
example configuration. Your data and your configuration live outside it:

| Variable | Purpose | Default |
|---|---|---|
| `FOLLOWSCORE_DATA_DIR` | Snapshots, exports, decision logs, the SQLite store, models, and reports | `~/.local/share/followscore` |
| `FOLLOWSCORE_CONFIG_DIR` | Your private `interests.yaml` and `policy.yaml` | falls back to `config/*.example.yaml` |

`.gitignore` excludes databases, JSONL/CSV/TSV exports, env files, snapshots,
Readwise exports, and private YAML configs. CI also fails if any data file is
tracked. DM input stores only who you interacted with and when, never message
content.

## CLI usage

```bash
export FOLLOWSCORE_DATA_DIR=~/.local/share/followscore
export FOLLOWSCORE_CONFIG_DIR=~/.config/followscore   # optional

followscore init

# Following snapshots: ingest older ones too, so unfollowed accounts keep their bios.
followscore ingest --following old_following.jsonl --snapshot-at 2026-11-15T00:00:00Z
followscore ingest --following following.jsonl \
  --likes likes.json --bookmarks bookmarks.json --posts my_posts.json \
  --readwise-highlights highlights.json --reader-docs reader_docs.json \
  --readwise-dm-saves dm_saves.json --decisions decisions.csv \
  --never-touch never_touch.txt --known-identity known.txt

followscore train            # cross-validated AUC / Brier + feature weights
followscore score            # bucket every current follow
followscore report           # Markdown + CSV triage report in $FOLLOWSCORE_DATA_DIR/reports
followscore stats
```

`followscore score --judge mock` runs the offline mock judge.
`followscore score --judge-labels labels.json` loads judge answers produced by
an external LLM from the rubric prompt that `followscore.judge` builds.

### Input formats

- **Following snapshot**: JSONL of user objects, a JSON list, or `{"data": [...]}`.
- **Likes / bookmarks**: `{"posts": [...], "users": [...] | {id: user}}`.
- **Your posts**: `{"posts": [...]}` with `referenced_tweets` /
  `referenced_posts` (`retweeted`, `quoted`, `replied_to`).
- **Readwise highlights**: `{"highlights": [...], "book_meta": {book_id: {...}}}`.
- **Reader docs**: `{"docs": [...]}`.
- **DM saves**: `[{"handle", "post_id", "ts"}]`.
- **Decisions**: CSV with `date,handle,user_id,status`, where status is `kept`,
  `unfollowed`, `suggested`, `never_touch`, or `known_identity`.

## Project layout

```text
src/followscore/
  config.py     YAML pillars, archetypes, thresholds; data/config dir resolution
  store.py      SQLite feature store keyed by user_id, with profile history
  ingest.py     X snapshots, likes, bookmarks, posts (quotes), Readwise, decisions
  features.py   four-axis features, affinity tiers, recency decay, training rows
  model.py      standardized, recency-weighted L2 logistic regression + CV metrics
  judge.py      LLM judge interface, rubric prompt, few-shot selection, mock judge
  policy.py     buckets, overrides, live-count-safe cut planning
  report.py     Markdown and CSV triage reports
  cli.py        followscore init | ingest | train | score | report | stats
config/         generic example configs
tests/          synthetic fixtures and regression tests
```

## License

MIT. See [LICENSE](LICENSE).
