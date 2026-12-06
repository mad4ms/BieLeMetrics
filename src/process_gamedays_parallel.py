"""Process several game days in parallel, one process per game day."""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

PATH_SCRIPT = os.path.join(os.path.dirname(__file__), "process_gamedays.py")


def run_gameday(gameday: int, path: str):
    """Run process_gamedays.py for one game day."""
    result = subprocess.run(
        [sys.executable, PATH_SCRIPT, str(gameday), "--path", path],
        capture_output=True,
        text=True,
    )
    return gameday, result.stdout, result.stderr


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=int, default=1, help="first game day")
    parser.add_argument("--last", type=int, default=20, help="last game day")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--path", default="data/raw")
    args = parser.parse_args()

    gamedays = range(args.first, args.last + 1)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(run_gameday, gameday, args.path)
            for gameday in gamedays
        ]
        for future in futures:
            gameday, stdout, stderr = future.result()
            print(f"Output for game day {gameday}: {stdout}")
            if stderr:
                print(f"Errors for game day {gameday}: {stderr}")


if __name__ == "__main__":
    main()
