"""Process all downloaded games, grouped by game day.

Sportradar and Kinexon files are paired by their match id, which both file
names carry (``..._id_<match id>_...``).
"""

import argparse
import os
import re
import sys
from collections import defaultdict
from glob import glob
from typing import Dict, List, Optional

sys.path.append(os.path.join(os.path.dirname(__file__), "../"))

from src.process_game import process_game  # noqa: E402

PATTERN_MATCH_ID = re.compile(r"_id_(\d+)_")
PATTERN_GAMEDAY = re.compile(r"_gd_(\d+)_")


def extract_match_id(file_name: str) -> Optional[str]:
    """Extract the match id from a file name."""
    match = PATTERN_MATCH_ID.search(os.path.basename(file_name))
    return match.group(1) if match else None


def extract_gameday(file_name: str) -> Optional[int]:
    """Extract the game day number from a file name."""
    match = PATTERN_GAMEDAY.search(os.path.basename(file_name))
    return int(match.group(1)) if match else None


def pair_game_files(
    list_files_sportradar: List[str], list_files_kinexon: List[str]
) -> Dict[int, List[Dict[str, str]]]:
    """Pair Sportradar and Kinexon files of the same match, by game day."""
    kinexon_by_match_id = {
        extract_match_id(path): path for path in list_files_kinexon
    }

    games_by_gameday = defaultdict(list)
    for path_sportradar in sorted(list_files_sportradar):
        match_id = extract_match_id(path_sportradar)
        path_kinexon = kinexon_by_match_id.get(match_id)
        gameday = extract_gameday(path_sportradar)
        if path_kinexon is None or gameday is None:
            print(f"No Kinexon file for {path_sportradar}, skipped.")
            continue
        games_by_gameday[gameday].append(
            {"sportradar": path_sportradar, "kinexon": path_kinexon}
        )
    return dict(games_by_gameday)


def run_sequential_processing_by_gameday(
    path_to_files: str, gameday: Optional[int] = None
) -> None:
    """Find the files of every game and process them game day by game day."""
    list_files_sportradar = glob(
        f"{path_to_files}/**/*sportradar.json", recursive=True
    )
    list_files_kinexon = glob(
        f"{path_to_files}/**/*kinexon.csv", recursive=True
    )
    print(f"Found {len(list_files_sportradar)} Sportradar files")
    print(f"Found {len(list_files_kinexon)} Kinexon files")

    games_by_gameday = pair_game_files(
        list_files_sportradar, list_files_kinexon
    )
    if gameday is not None:
        games_by_gameday = {gameday: games_by_gameday.get(gameday, [])}

    for current_gameday in sorted(games_by_gameday):
        print(f"Starting processing for game day {current_gameday}")
        for game in games_by_gameday[current_gameday]:
            process_game(game["sportradar"], game["kinexon"])
            print(f"Processed {game['sportradar']} and {game['kinexon']}")
        print(f"Completed processing for game day {current_gameday}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "gameday",
        nargs="?",
        type=int,
        help="game day to process (default: all)",
    )
    parser.add_argument(
        "--path", default="data/raw", help="directory of the raw files"
    )
    args = parser.parse_args()
    run_sequential_processing_by_gameday(args.path, args.gameday)


if __name__ == "__main__":
    main()
