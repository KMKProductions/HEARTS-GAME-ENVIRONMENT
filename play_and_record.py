"""Play Hearts against your agent in the browser and keep the game so train.py can learn from it.

    python play_and_record.py              # a new deal every game
    python play_and_record.py --seat 2     # sit in seat 2
    python play_and_record.py --seed 7     # a particular deal

It works like ``python -m sandbox play``: you play one seat and your agent plays the other three.
The differences: each game gets a fresh deal (``play`` always deals seed 0 unless told otherwise),
there is no move timer, and the game's recording is kept in human_games/ instead of being thrown
away. When the game is over, stop the server with Ctrl+C.

The next ``python train.py`` replays every finished game in human_games/ and learns from all four
players' moves, yours included. Unfinished games are skipped.
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

from sandbox.harness.environment import resolve_parameters
from sandbox.play import META, default_human_seat_index, launch_browser, local_config, resolved_layout

GAMES_DIR = Path(__file__).with_name("human_games")


def main() -> int:
    parser = argparse.ArgumentParser(description="Play your agent and keep the game for training.")
    parser.add_argument("--seed", type=int, help="deal to play (default: a new random deal)")
    parser.add_argument("--seat", type=int, help="your seat, 0-3 (default: the first human seat)")
    parser.add_argument("--port", type=int, default=0, help="loopback port, or 0 for any free one")
    parser.add_argument("--no-browser", action="store_true", help="serve without opening a browser")
    args = parser.parse_args()

    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(10**9)
    parameters = resolve_parameters(META)
    seat = args.seat if args.seat is not None else default_human_seat_index(resolved_layout(parameters))
    game_dir = GAMES_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}-seed{seed}"
    game_dir.mkdir(parents=True)
    config = local_config(
        seed=seed,
        mode="human",
        seat=seat,
        recording_dir=game_dir,
        step_limit=None,
        human_timeout_ms=None,  # no move timer: a timed-out move wouldn't be yours to learn from
        parameters=parameters,
    )
    print(f"deal {seed}, you are seat {seat}. Press Ctrl+C here when the game is over.")
    code = launch_browser(config, port=args.port, open_browser=not args.no_browser)
    print(f"game kept in {game_dir}; the next `python train.py` will learn from it.")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
