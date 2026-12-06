import pandas as pd

from src.utils.time_utils import epoch_ms_to_local_naive, utc_to_local_naive


def test_summer_time():
    assert utc_to_local_naive("2023-08-24T17:00:00+00:00") == pd.Timestamp(
        "2023-08-24 19:00:00"
    )


def test_winter_time():
    assert utc_to_local_naive("2023-12-03T17:00:00+00:00") == pd.Timestamp(
        "2023-12-03 18:00:00"
    )


def test_epoch_ms_matches_formatted_local_time():
    # Kinexon sample: ts in ms 1756313699550 = 27.08.2025 18:54:59.550
    local = epoch_ms_to_local_naive(pd.Series([1756313699550]))
    assert local.iloc[0] == pd.Timestamp("2025-08-27 18:54:59.550")
