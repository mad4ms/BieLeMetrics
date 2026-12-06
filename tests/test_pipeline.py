"""End to end: one synthetic game through scene cutting, throw detection and
feature extraction."""

import json

import numpy as np
import pandas as pd
import pytest

from src.process_game import process_game

MATCH_ID = "42300001"
# Kick-off 2023-12-03 17:00 UTC = 18:00 local time (winter time)
KICK_OFF_MS = int(pd.Timestamp("2023-12-03T17:00:00Z").value // 1_000_000)
SHOT_OFFSET_S = 120.0  # tagged two minutes after kick-off
THROW_OFFSET_S = SHOT_OFFSET_S - 3.0
FREQUENCY_HZ = 20


def iso_utc(offset_s: float) -> str:
    return (
        pd.Timestamp(KICK_OFF_MS, unit="ms", tz="UTC")
        + pd.Timedelta(seconds=offset_s)
    ).isoformat()


def build_positions() -> pd.DataFrame:
    rows = []
    times = np.arange(0, 180, 1 / FREQUENCY_HZ)
    for t in times:
        ts = KICK_OFF_MS + int(round(t * 1000))
        local = pd.Timestamp(ts, unit="ms", tz="UTC").tz_convert(
            "Europe/Berlin"
        )
        formatted = local.strftime("%d.%m.%Y %H:%M:%S.") + f"{ts % 1000:03d}"

        # Thrower of the home team runs towards the goal at x = 0
        player_x = 12.0 - 0.1 * max(0.0, min(t, THROW_OFFSET_S) - 100)
        # Ball: carried, swung forward by the arm, then thrown at 20 m/s
        frame = round((t - THROW_OFFSET_S) * FREQUENCY_HZ)
        swing = {-3: 0.5, -2: 0.8, -1: 1.05, 0: 1.1}
        if frame < -3:
            offset = 0.3
        elif frame <= 0:
            offset = swing[frame]
        else:
            offset = 1.1 + 20 * frame / FREQUENCY_HZ
        ball_x = max(0.5, player_x - offset)

        for league_id, number, name, group, x, y in [
            ("1", 7, "Thrower", 1, player_x, 10.0),
            ("2", 4, "Defender", 2, 6.0, 10.2),
            ("9", 1, "Keeper", 2, 1.0, 10.0),
            ("Ball1", 99, "Ball1 Ball", 3, ball_x, 10.0),
        ]:
            rows.append(
                {
                    "ts in ms": ts,
                    "formatted local time": formatted,
                    "sensor id": 0,
                    "mapped id": 0,
                    "number": number,
                    "full name": name,
                    "league id": league_id,
                    "group id": group,
                    "x in m": x,
                    "y in m": y,
                    "speed in m/s": 0.0,
                }
            )
    return pd.DataFrame(rows)


def build_timeline() -> dict:
    return {
        "sport_event": {
            "id": f"sr:sport_event:{MATCH_ID}",
            "venue": {"id": "sr:venue:1"},
            "competitors": [
                {"qualifier": "home", "name": "Home"},
                {"qualifier": "away", "name": "Away"},
            ],
        },
        "timeline": [
            {"id": 1, "type": "match_started", "time": iso_utc(0)},
            {
                "id": 2,
                "type": "shot_saved",
                "time": iso_utc(SHOT_OFFSET_S),
                "match_time": 2,
                "match_clock": "2:00",
                "competitor": "home",
                "players": [
                    {"type": "shot", "id": "sr:player:1", "name": "Thrower"},
                    {"type": "saved", "id": "sr:player:9", "name": "Keeper"},
                ],
            },
            {"id": 3, "type": "match_ended", "time": iso_utc(179)},
        ],
    }


@pytest.fixture()
def game_files(tmp_path):
    base = tmp_path / "data" / "raw" / "gameday_01"
    (base / "sportradar").mkdir(parents=True)
    (base / "kinexon").mkdir(parents=True)
    name = f"2023-12-03_gd_01_id_{MATCH_ID}_teams_Home_vs_Away"
    path_sportradar = base / "sportradar" / f"{name}_sportradar.json"
    path_kinexon = base / "kinexon" / f"{name}_kinexon.csv"
    path_sportradar.write_text(json.dumps(build_timeline()))
    build_positions().to_csv(path_kinexon, index=False)
    return str(path_sportradar), str(path_kinexon)


def test_synthetic_game(game_files):
    processor = process_game(*game_files)

    df = pd.read_csv(processor.path_file_result)
    assert "/processed/" in processor.path_file_result
    assert list(df["event_type"]) == ["shot_saved"]
    shot = df.iloc[0]

    # Scene and throw are found on the local clock (winter time, UTC+1)
    throw_local = pd.Timestamp("2023-12-03 18:00:00") + pd.Timedelta(
        seconds=THROW_OFFSET_S
    )
    assert abs(
        pd.Timestamp(shot["event_time_throw"]) - throw_local
    ) <= pd.Timedelta(seconds=0.5)
    assert shot["attack_direction"] == "right"
    assert shot["home_advantage"] == 1
    assert shot["distance_player_to_goal"] == pytest.approx(10.3, abs=0.3)
    assert shot["num_opponents_between_player_and_goal"] == 1
