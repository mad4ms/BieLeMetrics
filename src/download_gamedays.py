"""Download every game of a season, game day by game day.

The list of games is a CSV with the columns ``ID`` and ``Game Day``; it can
be created with ``GameDataManager.list_downloadable_games_of_season``.
"""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

PATH_SCRIPT = os.path.join(os.path.dirname(__file__), "download_game_by_id.py")


def load_game_data(file_path: str) -> pd.DataFrame:
    """Load the list of games."""
    return pd.read_csv(file_path)[["ID", "Game Day"]]


def download_game_subprocess(game_id: str, path_local: str) -> None:
    """Download one game in its own process."""
    subprocess.run(
        [sys.executable, PATH_SCRIPT, game_id, "--path", path_local],
        check=True,
    )


def download_games_for_gameday(
    game_ids: list, path_local: str, workers: int
) -> None:
    """Download all games of one game day in parallel."""
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                download_game_subprocess, game_id, path_local
            ): game_id
            for game_id in game_ids
        }
        for future in as_completed(futures):
            game_id = futures[future]
            try:
                future.result()
                print(f"Game {game_id} download completed.")
            except subprocess.CalledProcessError as error:
                print(f"Error downloading game {game_id}: {error}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "games_csv", help="CSV with the columns ID and Game Day"
    )
    parser.add_argument("--first", type=int, default=1, help="first game day")
    parser.add_argument("--last", type=int, default=None, help="last game day")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--path", default="./data/raw", help="target directory"
    )
    args = parser.parse_args()

    df_games = load_game_data(args.games_csv)
    grouped = df_games.groupby("Game Day")["ID"].apply(list).to_dict()
    for game_day, game_ids in sorted(grouped.items()):
        if game_day < args.first or (args.last and game_day > args.last):
            continue
        print(f"Starting download for game day {game_day}")
        download_games_for_gameday(game_ids, args.path, args.workers)
        print(f"Completed downloads for game day {game_day}\n")


if __name__ == "__main__":
    main()
