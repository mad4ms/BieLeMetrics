"""Download the Sportradar timeline and Kinexon positions of one game."""

import argparse

from dotenv import load_dotenv

from bielemetrics_kinexon_api_wrapper import load_credentials
from helper_download.GameDataManager import GameDataManager


def download_game(game_id: str, path_local: str = "./data/raw") -> None:
    """Download and store one game, e.g. ``sr:sport_event:42307421``."""
    load_dotenv()
    credentials = load_credentials()
    game_manager = GameDataManager(credentials)
    game_manager.download_game_data(game_id, True, path_local=path_local)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game_id", help="Sportradar sport event id")
    parser.add_argument(
        "--path", default="./data/raw", help="target directory"
    )
    args = parser.parse_args()
    download_game(args.game_id, args.path)


if __name__ == "__main__":
    main()
