# AGENTS.md

Instructions for AI coding agents and human contributors working on `x-followscore`.

## Privacy Invariant (Public Repository)

- This repository is **public**. NEVER commit real X handles, numeric user IDs, following snapshots, CSV decision logs, SQLite databases, or private configs.
- Keep all real user data outside the repo under `FOLLOWSCORE_DATA_DIR` (and optional `FOLLOWSCORE_CONFIG_DIR`).
- All tests must use invented synthetic fixtures only.

## Post-First Scoring Invariant (Required for Agents)

Scoring works much better when it reads what an account actually posts than when it trusts the account bio. Bios are a **weak fallback** (`bio_weight: 0.25` vs `post_weight: 1.0`) and frequently misrepresent an account: they are often empty, jokey, or outdated, and a good-sounding bio can belong to an account that mostly posts noise. Conversely, a minimal bio can hide a high-signal account.

Rules for any agent operating `followscore`:

1. **Never trust a bio-only score** for borderline accounts, or for any account in **Ask** or **Likely cut**. Treat such a score as provisional.
2. **Fill in post history before judging or recommending cuts.** After `score`, run `followscore needs-posts` (defaults: **Ask** and **Likely cut** accounts with fewer than 3 cached posts). Fetch recent authored posts for the returned accounts (e.g. 5–10 latest posts each), ingest them with `followscore ingest --account-posts <file>`, then re-run `followscore score`. Repeat until `needs-posts` returns nothing relevant or the posts cannot be retrieved.
3. **The judge must see recent posts, not bios alone.** Before running `followscore judge-export` / in-session judging on uncertain or cut-candidate accounts, make sure their recent posts have been ingested. In judging, base topic and archetype calls on `recent_posts`; use the bio only as a weak hint.
4. **Do not recommend or log a cut** for an account whose bucket rests on bio evidence alone while its recent posts are still missing. If posts genuinely cannot be fetched, flag the account as unresolved instead of cutting it.

## Scoring Policy & Default Weights (Source of Truth)

The canonical defaults live in `src/followscore/config.py` (`DEFAULT_POLICY`) and are mirrored in `config/policy.example.yaml`, `src/followscore/examples/policy.example.yaml`, `README.md`, and this file.

**Sync rule:** Whenever you change any policy rule, signal weight, affinity tier, recency half-life, or bucket threshold in `DEFAULT_POLICY`, you **must** update:
1. `config/policy.example.yaml` and `src/followscore/examples/policy.example.yaml`
2. `README.md`
3. `AGENTS.md` (this file)

`tests/test_docs_sync.py` enforces this invariant in `pytest` and will fail immediately on drift.

### Signal Hierarchy

- **Posts are primary (`post_weight: 1.0`):** Topic pillars and off-topic flags are scored primarily from cached posts in `account_posts` (captured from likes, bookmarks, referenced posts, and `--account-posts`).
- **Bios are a weak prior (`bio_weight: 0.25`):** Account bios are treated as a down-weighted fallback only. They are often empty, jokey, or outdated, so never rely on them alone for borderline, `Ask`, or `Likely cut` accounts (see the post-first invariant above).
- **Strong personal signal (`strong_kinds: [like, repost, reply, quote, dm]`):** Any post from an account that the user liked, reposted, replied to, quoted, or exchanged DMs with maps to strong affinity (**A2**).
- **Required post lookup:** Run `followscore needs-posts` to identify uncertain (`Ask` / `Likely cut`) accounts with fewer than 3 cached posts, pull their recent post history, and ingest it with `followscore ingest --account-posts` before categorizing, judging, or recommending cuts. The required loop is: `needs-posts` -> fetch recent posts -> `ingest --account-posts` -> `score`.
- **Label-leak guard:** Past `keep` / `cut` decisions must NEVER mutate model input features (such as `affinity_a2`). Decisions belong strictly to training labels and judge few-shot calibration examples; they are never bucket overrides.

### Affinity Tiers

- **A2 (strong):** `strong_saves: 5` or more deduplicated Readwise saves, OR any engagement in `strong_kinds` (`like`, `repost`, `reply`, `quote`, `dm`).
- **A1 (moderate):** `moderate_saves: 1` to 4 deduplicated saves, OR weak engagement (`bookmark`, `mention`).
- **A0 (none):** no saves and no engagements.

### Bucket Rules & Thresholds

- **Protect:** signal-driven only: `A2` affinity, an explicitly flagged `known_identity` (offline contact), or a judge `Protect` verdict with confidence >= `protect_confidence: 0.80`. Never suggested for unfollow and never backfilled.
- **No explicit overrides:** there are no `never_touch` or logged-`keep` hard overrides. Legacy `never_touch` rows/lists are ignored and `decide --never-touch` is deprecated. Logged `keep` / `cut` decisions are training labels and few-shot calibration examples only.
- **Likely keep:** On-pillar builder/founder/analyst (with `prominent_followers: 50000`, `A1`, post topic hit, or `P(keep) >= 0.60`), post-verified on-pillar in cold-start, model `likely_keep_prob: 0.60`, or judge `Likely keep`.
- **Likely cut:** `A0` affinity with `likely_cut_prob: 0.40` (or cold-start): off-topic, off-pillar noise archetype, dormant off-pillar, or off-pillar low probability.
- **Ask:** Uncertain accounts, reviewed in batches of `ask_batch_size: 20` ordered by uncertainty (`|P(keep) - 0.5|`).

### Recency, Feed Cost & Model Parameters

- **Recency:** `engagement_half_life_days: 180`, `decision_half_life_days: 365`, `dormant_after_days: 365`.
- **Feed cost:** `high_volume_posts_per_day: 20`, `repost_heavy_ratio: 0.7`.
- **Model:** `l2: 1.0`, `folds: 5`, `seed: 7`, `min_labels_per_class: 10` (below this, `score` runs cleanly in cold-start mode).

## Verification Checklist

Before committing or pushing:
1. `pytest -v` (all tests including `test_docs_sync.py` and label-leak / `U+2028` regressions pass).
2. `ruff check .` (zero warnings/errors).
3. Verify `git status` contains zero private files or personal data.
