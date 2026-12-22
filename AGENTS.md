# AGENTS.md

Instructions for AI coding agents and human contributors working on `x-followscore`.

## Privacy Invariant (Public Repository)

- This repository is **public**. NEVER commit real X handles, numeric user IDs, following snapshots, CSV decision logs, SQLite databases, or private configs.
- Keep all real user data outside the repo under `FOLLOWSCORE_DATA_DIR` (and optional `FOLLOWSCORE_CONFIG_DIR`).
- Keep review samples, decision evidence, judge exports, trained models, metrics and rebuilt databases private. Use a new directory outside any checkout for each rebuild.
- All tests must use invented synthetic fixtures only.

## Scoring Criteria (stated up front)

Every criterion that decides an account's bucket, in the order `score` applies them:

1. **Protect: known identity.** An explicitly flagged `known_identity` is **Protect**.
2. **Protect: strong affinity (A2).** `strong_saves: 5`+ deduplicated Readwise saves, or any `strong_kinds: [like, repost, reply, quote, dm]` engagement, is **Protect**.
3. **Locked/private accounts are a strong signal to unfollow** (`protected_account_cut: true`, default on). A protected (locked/private) X account, whether already protected or switched later, goes to **Likely cut** with reason `account is private/protected (locked account)`, unless rule 1 or 2 applies. When a newer following snapshot shows `protected: true`, the stored profile updates and the next `score` applies the rule.
4. **Judge Protect** with confidence >= `protect_confidence: 0.80` is **Protect**.
5. **Judge cut.** A judge `Likely cut` with confidence >= `judge_cut_confidence: 0.60` (after reading recent posts) is **Likely cut** regardless of model probability. A lower-confidence judge cut never leaves the account in **Likely keep** (Ask at most).
6. **Likely keep:** on-pillar builder/founder/analyst, post-verified on-pillar in cold-start, model `likely_keep_prob: 0.60`, or judge `Likely keep` with confidence >= `judge_cut_confidence: 0.60`.
7. **Likely cut:** `A0` with `likely_cut_prob: 0.40` (or cold-start): off-topic, off-pillar noise archetype, dormant off-pillar, or off-pillar low probability; a disagreeing judge `Likely keep` becomes **Ask**.
8. **Ask:** everything else.

**Post-cache invariance** means the model scores post content independently of cache size and capture source. Average topic and off-topic signals per post. Post relevance is the share of posts hitting a pillar (`post_topic_rate`). Keep cached post counts, post availability (`has_posts`), `post_topic_hits` and `feed_cost` out of the model. New evidence can change `P(keep)` through its content. After changing feature definitions, [evaluate and retrain](#compare-models-and-confirm-activation). A stale `model.json` triggers cold-start scoring.

## Post-First Scoring Invariant (Required for Agents)

Scoring works much better when it reads what an account actually posts than when it trusts the account bio. Bios are a **weak fallback** (`bio_weight: 0.25` vs `post_weight: 1.0`) and frequently misrepresent an account: they are often empty, jokey, or outdated, and a good-sounding bio can belong to an account that mostly posts noise. Conversely, a minimal bio can hide a high-signal account.

Rules for any agent operating `followscore`:

1. **Never trust a bio-only score** for borderline accounts, or for any account in **Ask** or **Likely cut**. Treat such a score as provisional.
2. **Fill in post history before judging or recommending cuts.** After `score`, run `followscore needs-posts` (defaults: **Ask** and **Likely cut** accounts with fewer than 3 cached posts). Fetch recent authored posts for the returned accounts (e.g. 5–10 latest posts each), ingest them with `followscore ingest --account-posts <file>`, then re-run `followscore score`. Repeat until `needs-posts` returns nothing relevant or the posts cannot be retrieved.
3. **The judge must see recent posts.** Ingest at least three post texts per target and rescore before `followscore judge-export`. Base topic and archetype calls on `recent_posts` and treat the bio as a weak hint. Copy each exported `user_id` and `evidence_id` into the verdict. Check `unresolved` on import and repeat review when `score` reports stale judge labels.
4. **Do not recommend or log a cut** for an account whose bucket rests on bio evidence alone while its recent posts are still missing. If posts genuinely cannot be fetched, flag the account as unresolved instead of cutting it.
5. **Honor `needs_posts`.** Ask and Likely cut accounts with fewer than three posts, including locked accounts, are provisional. Leave them out of projected reductions and backfill. Rescore after imports or new known identities. Each new score starts a fresh review. `next-batch --include-reviewed` revisits earlier decisions in the same run.
6. **Keep judge examples independent.** Exclude current targets from calibration examples. Mock labels stay local to their score run. Re-export affected accounts when `score --json` reports `stale_judge_labels`. Optional `topic_fit`, `originality` and `signal_to_noise` ratings range from 0 to 1. Omit unsupported ratings. Use `audit` to compare earlier verdicts with later choices only when the reviewed excerpts match.

## Training and evaluation workflow

### Collect explicit labels

1. After a fresh real score, use `uv run followscore review-sample --seed 7 --limit 20 --json` for blind review. It samples unlabelled accounts outside **Protect** with numeric IDs and at least three unchanged post texts. Show the reviewer the posts without predictions or buckets. Use `next-batch` for ordinary triage.
2. Record only the user's choices. Pass a JSON array to `uv run followscore decide --json-stdin --json` with one `user_id`, matching `evidence_id` and `decision` (`keep` or `cut`) per reviewed account. Omit undecided accounts. If the batch fails validation, rescore and review changed posts again. Never drop the evidence ID to force a stale choice through. A label does not authorize an unfollow.
3. Keep `timeline` statistics and judge ratings out of model inputs. Reply, repost, link and long-post shares need at least three texts from `--account-posts`. Cadence requires dates for all those texts spanning at least a day. Missing diagnostics mean insufficient evidence.

### Check the evidence before fitting

- Run `uv run followscore audit --json`. Inspect `labels` for eligible keeps and cuts, observed and reconstructed counts, superseded rows and exclusions. Check `missing_or_invalid_ids` and `legacy_judge_labels` before relying on imported history. Both `audit` and `evaluate` work on read-only copies of an existing store.
- Use the latest validly dated `keep`, `cut` or `approved_cut` per numeric ID for training and judge examples. Require a profile observed by the decision time and at least three frozen post texts. Never substitute today's profile, revive a superseded label or infer a keep from A2, a suggestion or following status.
- `decide` and `queue done` capture observed evidence in SQLite. `queue done --no-decide` skips the label. Imports and historical rebuilds use dated evidence through the decision instant, with date-only values interpreted as midnight UTC. To exclude reconstructed evidence, pass `--observed-only` consistently to `audit`, `evaluate` and `train`.

### Compare models and confirm activation

1. With at least two eligible keeps and two eligible cuts, run `uv run followscore evaluate --json`. All four variants share rows and folds. `full` is the default, `content` excludes personal signals, `nonnegative` constrains pillar weights to zero or above, and `no_topics` removes direct topic and off-topic features. Policy protections apply to every variant.
2. Compare calibrated `oof_brier` against `raw_brier` and the training folds' keep-rate `baseline_brier` (lower is better). Check ranking with `oof_auc` (higher is better). Inspect `chronological.tested` before citing performance on later days. Zero means no usable comparison. Historical metrics may come from different accounts.
3. Train the chosen variant explicitly, for example `uv run followscore train --variant full --json`. `ready_to_train` only checks label counts. Activation requires matching feature definitions, enough eligible labels in both classes at fit time and now, a nonconstant sigmoid calibration and stratified `oof_brier < baseline_brier`. Chronological metrics are advisory.
4. Check `activation_warning`, `model` and `metrics_path`. A failed activation check preserves an existing model and saves the fit to `model.candidate.json` with `train_metrics.candidate.json`. A first fit can produce an inactive `model.json`. Run `uv run followscore score --json` and check `cold_start`, `model_variant` and `calibration` before reporting results. Resume the `needs-posts` loop.

### Rebuild legacy evidence safely

Back up private data before opening an older store normally. The schema 7 upgrade adds decision evidence storage. Use `uv run followscore rebuild --out "$candidate" --json` to reconstruct missing historical evidence in a new private sibling directory. Add `--raw-dir` for dated exports. Observed snapshots stay frozen and the original model stays in the source directory.

Use `uv run followscore --data-dir "$candidate" --config-dir "$candidate/config" audit --json` and keep both global flags for evaluation, training and scoring on the copy. Compare label counts with the source audit. The copied queue is a snapshot. Reconcile later events and reservations before any switch and never execute from both copies. See the [README walkthrough](README.md#upgrading-an-existing-store).

## Scoring Policy & Default Weights (Source of Truth)

The canonical defaults live in `src/followscore/config.py` (`DEFAULT_POLICY`) and are mirrored in `config/policy.example.yaml`, `src/followscore/examples/policy.example.yaml`, `README.md`, and this file.

**Sync rule:** Whenever you add or change any scoring criterion, policy rule, signal weight, affinity tier, recency half-life, or bucket threshold in `DEFAULT_POLICY`, you **must** update:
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

An explicit `strong_kinds: []` treats every engagement as weak. The Readwise save thresholds still apply.

### Bucket Rules & Thresholds

- **Protect:** signal-driven only: `A2` affinity, an explicitly flagged `known_identity` (offline contact), or a judge `Protect` verdict with confidence >= `protect_confidence: 0.80`. Never suggested for unfollow and never backfilled.
- **No explicit overrides:** there are no `never_touch` or logged-`keep` hard overrides. Legacy `never_touch` rows/lists are ignored and `decide --never-touch` is deprecated. Logged `keep` / `cut` decisions are training labels and few-shot calibration examples only.
- **Locked/private accounts:** `protected_account_cut: true` routes protected X accounts to **Likely cut** unless `A2` or `known_identity`.
- **Judge verdicts:** judge `Likely cut` / `Likely keep` at confidence >= `judge_cut_confidence: 0.60` set the bucket; a judge cut is never overridden into **Likely keep** by the model.
- **Likely keep:** On-pillar builder/founder/analyst (with `prominent_followers: 50000`, `A1`, post topic hit, or `P(keep) >= 0.60`), post-verified on-pillar in cold-start, model `likely_keep_prob: 0.60`, or judge `Likely keep`.
- **Likely cut:** `A0` affinity with `likely_cut_prob: 0.40` (or cold-start): off-topic, off-pillar noise archetype, dormant off-pillar, or off-pillar low probability.
- **Ask:** Uncertain accounts, reviewed in batches of `ask_batch_size: 20` ordered by uncertainty (`|P(keep) - 0.5|`).

### Recency, Feed Cost & Model Parameters

- **Recency:** `engagement_half_life_days: 180`, `decision_half_life_days: 365`, `dormant_after_days: 365`.
- **Feed cost:** `high_volume_posts_per_day: 20`, `repost_heavy_ratio: 0.7`.
- **Model** uses class-balanced, recency-weighted logistic regression with nested calibration (`l2: 1.0`, `folds: 5`, `seed: 7`, `min_labels_per_class: 10`). If the [activation checks](#compare-models-and-confirm-activation) fail and no usable model remains, `score` runs in cold-start mode.

## Safe Unfollow Execution & Queue Invariant

`followscore` is offline only: no browser automation, no X API credentials, and no cookies live in this repository. The `followscore queue` commands hold the approved unfollow queue and the rate-limit log in SQLite. Execution defaults (`execution` in `policy.yaml`):

- `max_per_15m: 38`: at most 38 unfollows in any rolling 15 minutes.
- `max_per_hour: 100`: at most 100 unfollows in any rolling 60 minutes.
- `rate_limit_backoff_minutes: 180`: after a recorded rate limit, nothing is allowed for 3 hours.
- `min_delay_seconds: 4` and `max_delay_seconds: 12`: randomized delay between unfollows.

Rules for any agent executing unfollows:

1. **Never unfollow without explicit user approval** of the specific list. Only approved accounts go into `followscore queue add`.
2. **Use `followscore queue`** for every approved batch: `queue add` -> `queue next` -> browser unfollow -> `queue done` (which logs the `unfollowed` event and, by default, a `cut` decision). Use `queue remove` for items the user withdraws.
   Complete each reserved account with `queue done "$USER_ID" --reservation-id "$RESERVATION_ID"` using the numeric account ID and batch ID returned by `queue next`. Request a fresh reservation after cancellation and reapproval.
3. **Honor `allowed_now` and `wait_until`.** Never unfollow more accounts than `queue next` returns; when `allowed_now` is 0, wait until `wait_until` / `next_available_at`.
4. **Browser UI only, from the Following list.** Unfollow on `x.com/<your-handle>/following` through the signed-in browser instead of loading each profile. Never use X's internal API, undocumented endpoints, or copied session cookies or tokens.
5. **Look human.** Randomize delays between `min_delay_seconds: 4` and `max_delay_seconds: 12`, and vary round sizes and start times.
6. **On any throttle or error, stop immediately** and run `followscore queue rate-limit --detail "<what X showed>"`, tell the user X blocked or rate-limited the work, and back off for `rate_limit_backoff_minutes: 180`.
7. **Respect reservations and IDs.** `queue next` reserves accounts and capacity for 15 minutes. Use `queue list` to inspect. Discard expired batches and request a new one. Confirm each ID against its current handle. An all-digit handle needs the `@` prefix. Reconcile any failed completion log by ID before resuming, without repeating a confirmed action.
8. **Keep the batch ID.** Pass the `reservation_id` returned by `queue next` to `queue done --reservation-id` for each confirmed action. Reissued reservations require the current ID. Stop and reconcile a mismatch with the current worker before resuming.

## Environment & Tooling (uv)

- Use [`uv`](https://docs.astral.sh/uv/) and the project's isolated `.venv` to install and run `x-followscore`: `uv sync --extra dev`, then `uv run followscore ...`, `uv run pytest -v`, `uv run ruff check .`.
- `uv.lock` is committed. Keep it in sync: after changing dependencies in `pyproject.toml`, run `uv lock` and commit the updated `uv.lock`. CI installs with `uv sync --frozen --extra dev`.
- Dev tools (`pytest`, `ruff`) live in `[project.optional-dependencies] dev`, so the fallback `python -m venv .venv && pip install -e ".[dev]"` keeps working.
- Never commit `.venv/`.

## Verification Checklist

Before committing or pushing:
1. `uv run pytest -v` (all tests including `test_docs_sync.py` and label-leak / `U+2028` regressions pass).
2. `uv run ruff check .` (zero warnings/errors).
3. Verify `git status` contains zero private files or personal data.
