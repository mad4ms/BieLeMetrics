from src.process_gamedays import (
    extract_gameday,
    extract_match_id,
    pair_game_files,
)

SPORTRADAR = [
    "data/raw/gameday_01/sportradar/2023-08-24_gd_01_id_42307423_teams_A_vs_B_sportradar.json",
    "data/raw/gameday_01/sportradar/2023-08-24_gd_01_id_42307421_teams_C_vs_D_sportradar.json",
    "data/raw/gameday_02/sportradar/2023-08-31_gd_02_id_42307435_teams_E_vs_F_sportradar.json",
]
KINEXON = [
    "data/raw/gameday_02/kinexon/2023-08-31_gd_02_id_42307435_teams_E_vs_F_kinexon.csv",
    "data/raw/gameday_01/kinexon/2023-08-24_gd_01_id_42307421_teams_C_vs_D_kinexon.csv",
    "data/raw/gameday_01/kinexon/2023-08-24_gd_01_id_42307423_teams_A_vs_B_kinexon.csv",
]


def test_extract_ids():
    assert extract_match_id(SPORTRADAR[0]) == "42307423"
    assert extract_gameday(SPORTRADAR[2]) == 2


def test_files_are_paired_by_match_id():
    games = pair_game_files(SPORTRADAR, KINEXON)
    assert sorted(games) == [1, 2]
    for gameday_games in games.values():
        for game in gameday_games:
            assert extract_match_id(game["sportradar"]) == extract_match_id(
                game["kinexon"]
            )


def test_game_without_tracking_is_skipped():
    games = pair_game_files(SPORTRADAR, KINEXON[:1])
    assert list(games) == [2]
