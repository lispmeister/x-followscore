from pathlib import Path

from followscore.config import load_config
from followscore.features import affinity_tier, build_features, topic_scores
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

CFG = load_config()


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
    assert affinity_tier(0, {"like"}, CFG) == "A1"
    assert affinity_tier(0, {"quote"}, CFG) == "A2"
    assert affinity_tier(0, {"reply"}, CFG) == "A2"
    assert affinity_tier(0, set(), CFG, logged_keep=True) == "A2"


def test_four_axes_on_synthetic_follows(store: Store, raw_dir: Path) -> None:
    _load_all(store, raw_dir)
    feats = build_features(store, CFG)
    assert set(feats) == store.current_following_ids()
    alice = feats["101"]
    assert alice.pillars["software_open_source"] > 0
    assert alice.archetype == "builder_researcher"
    assert alice.decision == "keep" and alice.affinity == "A2"
    # laura was liked -> A1; erin was quoted -> A2
    assert feats["112"].affinity == "A1"
    assert feats["105"].affinity == "A2"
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
    assert verdicts["101"].bucket == PROTECT  # logged keep
    assert verdicts["105"].bucket == PROTECT  # quoted -> A2
    assert verdicts["108"].bucket == PROTECT  # never-touch
    assert verdicts["106"].bucket == PROTECT  # known identity, cryptic bio
    assert verdicts["112"].bucket == LIKELY_KEEP  # on-pillar builder, liked
    assert verdicts["109"].bucket == LIKELY_CUT  # dormant, off-pillar, no affinity
    # a single Readwise save is only moderate affinity: never hard-protected by itself
    grace = feats["107"]
    assert grace.readwise_saves == 1 and grace.affinity == "A1"
    assert verdicts["107"].bucket != PROTECT


def test_single_save_does_not_protect_and_high_followers_do_not_protect() -> None:
    from followscore.features import AccountFeatures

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
