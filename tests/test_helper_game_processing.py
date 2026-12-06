import pytest

from src.processing.helper_processing.helper_game_processing import (
    add_missing_goalkeeper_to_events,
    calc_goalkeeper_efficiency,
)


def shot(event_id, event_type, competitor, goalkeeper="sr:player:9"):
    players = [{"type": "shot", "id": "sr:player:1", "name": "Shooter"}]
    if goalkeeper:
        players.append(
            {"type": "goalkeeper", "id": goalkeeper, "name": "Keeper"}
        )
    return {
        "id": event_id,
        "type": event_type,
        "competitor": competitor,
        "players": players,
        "id_goalkeeper": goalkeeper,
        "name_goalkeeper": "Keeper",
    }


def test_goalkeeper_save_rate_uses_previous_shots_only():
    events = {
        1: shot(1, "shot_saved", "home"),
        2: shot(2, "score_change", "home"),
        3: shot(3, "shot_saved", "home"),
        4: shot(4, "score_change", "home"),
        5: {"id": 5, "type": "timeout", "id_goalkeeper": None},
    }
    calc_goalkeeper_efficiency(events, {})

    assert events[1]["goalkeeper_efficiency"] == 0
    assert events[2]["goalkeeper_efficiency"] == pytest.approx(1.0)
    assert events[3]["goalkeeper_efficiency"] == pytest.approx(0.5)
    assert events[4]["goalkeeper_efficiency"] == pytest.approx(2 / 3)
    assert events[4]["total_shots_saved"] == 2
    assert events[4]["total_goals_conceded"] == 1
    assert "goalkeeper_efficiency" not in events[5]


def test_goalkeeper_ids_with_and_without_prefix_are_one_goalkeeper():
    events = {
        1: shot(1, "shot_saved", "home", goalkeeper="sr:player:9"),
        2: shot(2, "score_change", "home", goalkeeper="9"),
    }
    calc_goalkeeper_efficiency(events, {})
    assert events[2]["total_shots_saved"] == 1


def test_goalkeeper_from_tracking_scene(tmp_path):
    scene = tmp_path / "scene.csv"
    scene.write_text("league_id,full_name\n9,Keeper\n1,Shooter\n")
    with_goalkeeper = shot(1, "shot_saved", "home")
    without_goalkeeper = shot(2, "shot_off_target", "home", goalkeeper=None)
    without_goalkeeper["path_kinexon"] = str(scene)
    no_scene = shot(3, "shot_off_target", "away", goalkeeper=None)

    events = {1: with_goalkeeper, 2: without_goalkeeper, 3: no_scene}
    add_missing_goalkeeper_to_events(events)

    assert events[1]["id_goalkeeper"] == "9"
    assert events[2]["id_goalkeeper"] == "9"
    assert events[3]["id_goalkeeper"] is None
