"""Per-day outputs (review 2.2): another day's leaders never overwrite the base day's."""
from platoonwave import config


def test_base_day_keeps_original_names():
    assert config.day_suffix(None) == ""
    assert config.day_suffix(config.WAVEX.date) == ""
    assert config.leaders_path().name == "virtual_leaders.parquet"
    assert config.leaders_path(config.WAVEX.date) == config.leaders_path()


def test_other_day_gets_its_own_file():
    other = "2024-06-12" if config.WAVEX.date != "2024-06-12" else "2024-06-13"
    assert config.day_suffix(other) == f"_{other}"
    assert config.leaders_path(other).name == f"virtual_leaders_{other}.parquet"
    assert config.leaders_path(other).parent == config.leaders_path().parent
