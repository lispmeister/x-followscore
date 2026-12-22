from pathlib import Path

from followscore.config import PACKAGED_CONFIG_DIR, load_config
from followscore.features import (
    AccountFeatures,
    affinity_tier,
    build_features,
    model_feature_names,
    model_vector,
    topic_scores,
)
from followscore.ingest import (
    ingest_activity,
    ingest_decisions,
    ingest_following,
    ingest_handle_list,
    ingest_posts,
    ingest_reader_docs,
    ingest_readwise_dm_saves,
    ingest_readwise_highlights,
    set_live_following,
)
from followscore.policy import (
    ASK,
    LIKELY_CUT,
    LIKELY_KEEP,
    PROTECT,
    Verdict,
    classify,
    following_count,
    plan_cuts,
)
from followscore.store import Store

CFG = load_config(PACKAGED_CONFIG_DIR)


def _load_all(store: Store, raw: Path) -> None:
    ingest_following(store, raw / "following_old.jsonl", taken_at="2026-11-15T00:00:00Z")
    ingest_following(store, raw / "following_current.jsonl", taken_at="2026-12-10T00:00:00Z")
    ingest_activity(store, raw / "likes.json", "like")
    ingest_activity(store, raw / "bookmarks.json", "bookmark")
    ingest_posts(store, raw / "posts.json")
    ingest_readwise_highlights(store, raw / "highlights.json")
    ingest_reader_docs(store, raw / "reader_docs.json")
    ingest_readwise_dm_saves(store, raw / "dm_saves.json")
    ingest_decisions(store, raw / "decisions.csv")


def test_word_boundary_topic_matching() -> None:
    s = topic_scores("Designing my workspace and workflow tools.", CFG)
    assert s["space"] == 0.0
    assert topic_scores("Launch vehicles and orbital mechanics", CFG)["space"] > 0


def test_affinity_tiers_are_tiered() -> None:
    assert affinity_tier(0, set(), CFG) == "A0"
    assert affinity_tier(1, set(), CFG) == "A1"
    assert affinity_tier(4, set(), CFG) == "A1"
    assert affinity_tier(5, set(), CFG) == "A2"
    # Bookmark/mention are moderate (A1); like/repost/reply/quote/dm are strong (A2).
    assert affinity_tier(0, {"bookmark"}, CFG) == "A1"
    assert affinity_tier(0, {"mention"}, CFG) == "A1"
    assert affinity_tier(0, {"like"}, CFG) == "A2"
    assert affinity_tier(0, {"repost"}, CFG) == "A2"
    assert affinity_tier(0, {"quote"}, CFG) == "A2"
    assert affinity_tier(0, {"reply"}, CFG) == "A2"
    assert affinity_tier(0, {"dm"}, CFG) == "A2"


def test_label_leak_guard_kept_decision_never_mutates_model_features(
    store: Store, raw_dir: Path
) -> None:
    """Regression test for v9.0 label leak: logging 'keep' must NOT set affinity_a2."""
    ingest_following(store, raw_dir / "following_current.jsonl", taken_at="2026-12-10T00:00:00Z")
    before = build_features(store, CFG)["106"]
    vec_before = model_vector(before, CFG)
    assert before.affinity == "A0"

    store.add_decision(
        "keep", user_id="106", username="frank_cryptic", decided_at="2026-12-11T00:00:00Z"
    )
    store.commit()

    after = build_features(store, CFG)["106"]
    vec_after = model_vector(after, CFG)
    assert after.decision == "keep"
    assert after.affinity == "A0"
    assert vec_after == vec_before
    idx_a2 = model_feature_names(CFG).index("affinity_a2")
    assert vec_after[idx_a2] == 0.0
    # A logged keep is a training label / few-shot example only: without signals
    # (A2, known_identity, high-confidence judge Protect) it does NOT force Protect.
    assert classify(after, CFG).bucket != PROTECT


def test_post_first_scoring_beats_weak_bio(store: Store) -> None:
    """Posts are the primary content signal (weight 1.0); bios are a weak prior (0.25)."""
    store.upsert_account(
        {
            "user_id": "201",
            "username": "bio_only",
            "name": "Bio Only",
            "description": "Nuclear fusion reactors.",
        },
        observed_at="2026-12-10T00:00:00Z",
    )
    store.upsert_account(
        {"user_id": "202", "username": "post_only", "name": "Post Only", "description": ""},
        observed_at="2026-12-10T00:00:00Z",
    )
    store.upsert_account_post(
        "p202_1",
        "202",
        created_at="2026-12-09T00:00:00Z",
        text="New benchmark on nuclear fusion reactors and plasma confinement.",
        source="account_posts",
    )
    store.add_snapshot(["201", "202"], "2026-12-10T00:00:00Z")
    store.commit()

    feats = build_features(store, CFG)
    f_bio = feats["201"]
    f_post = feats["202"]
    assert f_bio.bio_topic_hits == 1 and f_bio.post_topic_hits == 0
    assert f_post.bio_topic_hits == 0 and f_post.post_topic_hits == 1
    assert f_post.cached_post_count == 1
    assert len(f_post.recent_posts) == 1
    assert f_post.pillars["energy_nuclear"] > f_bio.pillars["energy_nuclear"] * 3.0
    # In cold-start mode, post-verified on-pillar account is Likely keep.
    assert classify(f_post, CFG).bucket == LIKELY_KEEP


def test_four_axes_on_synthetic_follows(store: Store, raw_dir: Path) -> None:
    _load_all(store, raw_dir)
    feats = build_features(store, CFG)
    assert set(feats) == store.current_following_ids()
    alice = feats["101"]
    assert alice.pillars["software_open_source"] > 0
    assert alice.archetype == "builder_researcher"
    # alice was reposted -> A2; bob was quoted -> A2; laura was liked -> A2; grace bookmarked -> A1
    assert alice.decision == "keep" and alice.affinity == "A2"
    assert feats["112"].affinity == "A2"
    assert feats["105"].affinity == "A2"
    assert feats["107"].affinity == "A1"
    assert feats["109"].dormant
    assert feats["110"].pillars["space"] == 0.0


def test_policy_buckets(store: Store, raw_dir: Path, tmp_path: Path) -> None:
    _load_all(store, raw_dir)
    nt = tmp_path / "never.txt"
    nt.write_text("handle\nheidi_brand\n", encoding="utf-8")
    ingest_handle_list(store, nt, "never_touch")
    ki = tmp_path / "known.txt"
    ki.write_text("frank_cryptic\n", encoding="utf-8")
    ingest_handle_list(store, ki, "known_identity")
    feats = build_features(store, CFG)
    verdicts = {uid: classify(f, CFG) for uid, f in feats.items()}
    assert verdicts["101"].bucket == PROTECT  # reposted -> A2 (logged keep is not an override)
    assert verdicts["105"].bucket == PROTECT  # quoted/liked -> A2
    # legacy never-touch list is ignored: heidi_brand is scored on signals only
    assert verdicts["108"].bucket != PROTECT
    assert verdicts["106"].bucket == PROTECT  # known identity, cryptic bio
    assert verdicts["112"].bucket == PROTECT  # liked -> strong signal A2
    assert verdicts["109"].bucket == LIKELY_CUT  # dormant, off-pillar, no affinity
    # a single Readwise save + bookmark is only moderate affinity (A1): never hard-protected
    grace = feats["107"]
    assert grace.readwise_saves == 1 and grace.affinity == "A1"
    assert verdicts["107"].bucket != PROTECT


def test_single_save_does_not_protect_and_high_followers_do_not_protect() -> None:
    f = AccountFeatures(
        user_id="1",
        username="carol_promo",
        name="Carol",
        description="airdrop",
        followers=5_000_000,
        off_topic={"crypto_promoter": 1.0},
        affinity="A1",
        readwise_saves=1,
    )
    assert classify(f, CFG, keep_prob=0.1).bucket == ASK
    f.affinity = "A0"
    f.readwise_saves = 0
    assert classify(f, CFG, keep_prob=0.1).bucket == LIKELY_CUT


def test_following_count_prefers_latest_snapshot_over_stale_live(
    store: Store, raw_dir: Path
) -> None:
    set_live_following(store, 2149, "2026-11-01T00:00:00Z")
    ingest_following(store, raw_dir / "following_old.jsonl", taken_at="2026-11-15T00:00:00Z")
    ingest_following(store, raw_dir / "following_current.jsonl", taken_at="2026-12-10T00:00:00Z")
    assert following_count(store) == (len(CURRENT_IDS_SAFE()), "snapshot")
    set_live_following(store, 8, "2026-12-12T00:00:00Z")
    assert following_count(store) == (8, "live")


def CURRENT_IDS_SAFE() -> list[str]:
    from conftest import CURRENT_IDS

    return CURRENT_IDS


def test_stale_count_does_not_trigger_backfill(store: Store, raw_dir: Path) -> None:
    ingest_following(store, raw_dir / "following_current.jsonl", taken_at="2026-12-10T00:00:00Z")
    set_live_following(store, 2149, "2026-11-01T00:00:00Z")  # stale, from before the snapshot
    cfg = load_config()
    cfg.policy["target_following"] = 995
    verdicts = {
        "a": Verdict("a", ASK, "uncertain", 0.5),
        "b": Verdict("b", PROTECT, "keep", 0.9),
        "c": Verdict("c", LIKELY_CUT, "cut", 0.2),
    }
    plan = plan_cuts(verdicts, store, cfg)
    assert plan["following_count"] == 9
    assert plan["backfill_cuts"] == []


def test_backfill_only_above_target_and_never_protected(store: Store, raw_dir: Path) -> None:
    ingest_following(store, raw_dir / "following_current.jsonl", taken_at="2026-12-10T00:00:00Z")
    cfg = load_config()
    cfg.policy["target_following"] = 5
    verdicts = {
        "a": Verdict("a", ASK, "?", 0.55),
        "b": Verdict("b", ASK, "?", 0.45),
        "p": Verdict("p", PROTECT, "keep", 0.1),
        "k": Verdict("k", LIKELY_KEEP, "keep", 0.8),
    }
    plan = plan_cuts(verdicts, store, cfg)
    assert plan["backfill_cuts"] == ["b", "a"]
    assert "p" not in plan["backfill_cuts"]


def test_kept_decision_trains_model_and_few_shots_without_forcing_protect(
    store: Store, raw_dir: Path
) -> None:
    from followscore.features import training_rows
    from followscore.judge import select_few_shots

    ingest_following(store, raw_dir / "following_current.jsonl", taken_at="2026-12-10T00:00:00Z")
    for uid in ("106", "109"):
        for i in range(3):
            store.upsert_account_post(uid + str(i), uid, text=f"note {i}", created_at="2026-12-09")
    store.add_decision(
        "keep", user_id="106", username="frank_cryptic", decided_at="2026-12-11T00:00:00Z"
    )
    store.add_decision(
        "cut", user_id="109", username="ivan_dormant", decided_at="2026-12-11T00:00:00Z"
    )
    store.commit()

    rows, labels, _weights, _info = training_rows(store, CFG)
    assert len(rows) == 2 and sorted(labels) == [0, 1]
    feats = build_features(store, CFG)
    shots = select_few_shots(feats)
    assert any(s.get("user_decision") == "keep" for s in shots)
    # ...but the kept decision alone never puts the account in Protect.
    assert feats["106"].decision == "keep"
    assert classify(feats["106"], CFG).bucket != PROTECT


def test_legacy_never_touch_decision_is_ignored(store: Store, raw_dir: Path) -> None:
    ingest_following(store, raw_dir / "following_current.jsonl", taken_at="2026-12-10T00:00:00Z")
    store.add_decision(
        "never_touch", user_id="108", username="heidi_brand", decided_at="2026-12-11T00:00:00Z"
    )
    store.commit()
    f = build_features(store, CFG)["108"]
    assert classify(f, CFG).bucket != PROTECT


def test_protect_is_signal_driven_a2_known_identity_or_confident_judge() -> None:
    base = dict(
        user_id="1", username="example_account", name="Example", description="", followers=100
    )
    # A2 behavioral affinity protects.
    assert (
        classify(AccountFeatures(**base, affinity="A2", engagement_kinds=["like"]), CFG).bucket
        == PROTECT
    )
    # Explicit known_identity protects.
    assert classify(AccountFeatures(**base, known_identity=True), CFG).bucket == PROTECT
    # Judge Protect only protects at high confidence.
    f = AccountFeatures(**base, affinity="A0")
    hi = {"suggested_bucket": PROTECT, "confidence": 0.9, "reason": "close collaborator"}
    lo = {"suggested_bucket": PROTECT, "confidence": 0.5, "reason": "maybe"}
    none = {"suggested_bucket": PROTECT, "reason": "no confidence given"}
    assert classify(f, CFG, judge=hi).bucket == PROTECT
    assert classify(f, CFG, judge=lo).bucket != PROTECT
    assert classify(f, CFG, judge=none).bucket != PROTECT
    # Explicit overrides no longer exist.
    kept = AccountFeatures(**base, affinity="A0", decision="keep", never_touch=True)
    assert classify(kept, CFG, keep_prob=0.1).bucket != PROTECT
