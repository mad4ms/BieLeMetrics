"""Synchronise one game and extract the features of its shots."""

import argparse
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "../"))

from src.processing.game_processor import GameProcessor  # noqa: E402


def process_game(
    path_file_sportradar: str,
    path_file_kinexon: str,
    render_events: bool = False,
    plot_syncing: bool = False,
) -> GameProcessor:
    """Process a game: cut the scenes, find the throws, compute features."""
    return GameProcessor(
        path_file_sportradar,
        path_file_kinexon,
        render_events=render_events,
        plot_syncing=plot_syncing,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path_file_sportradar", help="Sportradar timeline JSON"
    )
    parser.add_argument("path_file_kinexon", help="Kinexon positions CSV")
    parser.add_argument(
        "--render", action="store_true", help="render a video of every shot"
    )
    parser.add_argument(
        "--plot-syncing",
        action="store_true",
        help="plot the throw detection of every shot",
    )
    args = parser.parse_args()

    process_game(
        args.path_file_sportradar,
        args.path_file_kinexon,
        render_events=args.render,
        plot_syncing=args.plot_syncing,
    )


if __name__ == "__main__":
    main()
