"""The API wrappers from the git submodules are installed and importable."""

import pytest


def test_kinexon_wrapper_importable():
    wrapper = pytest.importorskip("bielemetrics_kinexon_api_wrapper")
    for name in [
        "load_credentials",
        "login",
        "authenticate",
        "make_api_request",
        "fetch_team_ids",
        "fetch_event_ids",
        "fetch_game_csv_data",
        "get_available_metrics_and_events",
    ]:
        assert callable(getattr(wrapper, name))


def test_sportradar_wrapper_importable():
    pytest.importorskip("sportradar")
    from sportradar import Handball

    assert Handball.Handball
