from pathlib import Path

from followscore.config import data_dir, load_config, word_boundary_pattern
from followscore.store import Store


def test_store_tables(store: Store) -> None:
    counts = store.table_counts()
    for t in (
        "accounts",
        "snapshots",
        "engagements",
        "readwise_saves",
        "decisions",
        "judge_labels",
        "scores",
        "meta",
    ):
        assert t in counts


def test_blank_profile_never_overwrites_bio(store: Store) -> None:
    store.upsert_account(
        {"user_id": "1", "username": "alice_systems", "description": "Compilers."},
        observed_at="2026-11-01T00:00:00+00:00",
    )
    store.upsert_account(
        {"user_id": "1", "username": "alice_systems", "description": ""},
        observed_at="2026-12-01T00:00:00+00:00",
        source="likes",
    )
    assert store.get_account("1")["description"] == "Compilers."
    assert store.historical_profile("1")["description"] == "Compilers."


def test_newer_nonblank_profile_updates(store: Store) -> None:
    store.upsert_account(
        {"user_id": "1", "description": "old"}, observed_at="2026-11-01T00:00:00+00:00"
    )
    store.upsert_account(
        {"user_id": "1", "description": "new"}, observed_at="2026-12-01T00:00:00+00:00"
    )
    store.upsert_account(
        {"user_id": "1", "description": "stale"}, observed_at="2026-10-01T00:00:00+00:00"
    )
    assert store.get_account("1")["description"] == "new"


def test_data_dir_env(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FOLLOWSCORE_DATA_DIR", str(tmp_path / "priv"))
    assert data_dir() == tmp_path / "priv"
    assert data_dir(tmp_path / "other") == tmp_path / "other"


def test_example_configs_load() -> None:
    cfg = load_config()
    names = {g.name for g in cfg.pillars}
    assert {"ai_research", "space", "energy_nuclear"} <= names
    assert cfg.policy_get("affinity", "strong_saves") == 5


def test_private_config_dir_overrides(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "policy.yaml").write_text("affinity:\n  strong_saves: 9\n", encoding="utf-8")
    monkeypatch.setenv("FOLLOWSCORE_CONFIG_DIR", str(tmp_path))
    cfg = load_config()
    assert cfg.policy_get("affinity", "strong_saves") == 9
    assert cfg.policy_get("affinity", "moderate_saves") == 1  # defaults kept


def test_word_boundaries() -> None:
    assert word_boundary_pattern("space") == r"\b(?:space)\b"
    cfg = load_config()
    space = next(g for g in cfg.pillars if g.name == "space")
    assert space.regex.search("workspace design") is None
    assert space.regex.search("deep space") is not None
    energy = next(g for g in cfg.pillars if g.name == "energy_nuclear")
    assert "energy" not in [p.lower() for p in energy.patterns]
