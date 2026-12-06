import pandas as pd
import pytest

from src.core.game_event_features import GameEventFeatures


def moment(rows):
    return pd.DataFrame(
        rows, columns=["league_id", "group_id", "pos_x", "pos_y", "speed"]
    )


def event(attack_direction, player_x):
    return {
        "attack_direction": attack_direction,
        "pos_x_player": player_x,
        "pos_y_player": 10.0,
        "pos_x_ball": player_x,
        "pos_y_ball": 10.5,
        "pos_x_goalkeeper": None,
        "pos_y_goalkeeper": None,
        "id_player": "sr:player:1",
        "id_goalkeeper": "sr:player:9",
        "id_ball": "Ball1",
        "competitor": "home",
    }


@pytest.mark.parametrize(
    "attack_direction, player_x, defender_x, goal_x",
    [("right", 8.0, 4.0, 0), ("left", 32.0, 36.0, 40)],
)
def test_opponents_between_player_and_goal(
    attack_direction, player_x, defender_x, goal_x
):
    data = moment(
        [
            ("1", 1, player_x, 10.0, 3.0),  # thrower
            ("2", 2, defender_x, 10.0, 1.0),  # defender in the shot area
            ("3", 2, defender_x, 18.0, 1.0),  # defender outside of it
            ("9", 2, goal_x, 10.0, 0.0),  # goalkeeper
            ("Ball1", 3, player_x, 10.5, 9.0),
        ]
    )
    features = GameEventFeatures(event(attack_direction, player_x), data)
    assert features.goal_position_x == goal_x
    features.calculate_features()
    assert features.num_opponents_between_player_and_goal == 1
    assert features.distance_player_to_goal == pytest.approx(
        abs(player_x - goal_x)
    )


def test_features_do_not_override_event_fields():
    data = moment([("1", 1, 8.0, 10.0, 3.0)])
    features = GameEventFeatures(event("right", 8.0), data)
    features.calculate_features()
    assert "home_advantage" not in features.get_features()


def test_missing_player_position_is_reported_not_raised():
    data = moment([("2", 2, 4.0, 10.0, 1.0)])
    payload = event("right", 8.0)
    payload["pos_x_player"] = payload["pos_y_player"] = None
    features = GameEventFeatures(payload, data)
    features.calculate_features()
    assert features.num_opponents_between_player_and_goal is None
