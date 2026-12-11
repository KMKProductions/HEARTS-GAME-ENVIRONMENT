"""Train the agent's learned move scores by playing Hearts locally, then save model.json.

    python train.py                                # full run
    python train.py --iterations 2 --games 500     # quick try

This is batch Monte Carlo reinforcement learning:

1. Play games with the current agent. Some moves are random (exploration) so the agent also
   sees where other cards lead. ``Agent.learn`` records each move's features and the agent's
   score at that moment.
2. When a game ends, each recorded move gets its return: minus the points the agent took from
   that move's trick to the end of the game (shooting the moon included).
3. Fit the weights by ridge regression, so each card's score predicts its return.
4. Repeat with the new weights, testing each round on deals it never trained on.

Games you played with ``python play_and_record.py`` are replayed too, and every move in them
(yours and the agent's) is added to each fit, counted ``--human-weight`` times (default 20) since
there are far fewer of them than bot games.

In play, the agent keeps the rules' card unless the model rates another card better by more than
a margin, which is chosen at the end on another set of test deals. model.json is written only if
the learned agent beats the rules alone there. This script is for your machine only: the agent
never imports it, and it may use the rest of ``sandbox/`` and numpy.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

import agent as A
from sandbox.env import META, make_env
from sandbox.env.hearts import rules
from sandbox.harness.environment import resolve_parameters

TRAIN_OPPONENTS = ("naive", "random", "dumper", "rules", "self")
TEST_OPPONENTS = ("naive", "random", "dumper", "rules")
PARAMETERS = resolve_parameters(META)
# Games you played with play_and_record.py.
HUMAN_GAMES = Path(__file__).with_name("human_games")


def points(card: int) -> int:
    return 13 if card == 36 else (1 if card // 13 == 3 else 0)


def scripted_move(kind: str, obs, legal: list[int], rng: random.Random) -> int:
    """Simple built-in opponents. naive: lowest card. random: any legal card. dumper: drops the
    queen and high hearts when out of the suit, plays the highest card under the winner."""
    if kind == "naive":
        return min(legal, key=lambda c: (c % 13, c // 13))
    if kind == "random":
        return rng.choice(legal)
    trick = obs["observation"]["current_trick"]
    if not trick:
        return min(legal, key=lambda c: c % 13)
    led = trick[0]["card"]["suit"]
    if all(c // 13 != led for c in legal):
        return max(legal, key=lambda c: (points(c), c % 13))
    best = max(e["card"]["rank"] - 2 for e in trick if e["card"]["suit"] == led)
    under = [c for c in legal if c % 13 < best]
    return max(under, key=lambda c: c % 13) if under else min(legal, key=lambda c: c % 13)


def make_agent(model: dict | None, explore: float = 0.0, record: bool = False) -> A.Agent:
    player = A.Agent()
    player.model = model
    # The per-move look-ahead takes up to a quarter second a move: far too slow for thousands of
    # training games, and the scores being learned are for the rules' own choices anyway.
    player.lookahead = False
    player.explore = explore
    player.experience = [] if record else None
    return player


def play_game(seed: int, opponent: str, learner: dict | None, *,
              explore: float = 0.0, record: bool = False):
    """Play one deal. The learner sits at seat ``seed % 4`` (every seat when opponent is "self").

    Returns (the learner's final penalty at its seat, [(features, return), ...] if recording).
    """
    rng = random.Random(seed * 7 + 1)
    seat = seed % 4
    env = make_env(PARAMETERS)
    env.reset(seed=seed)
    agents: dict[str, A.Agent | None] = {}
    for s in range(4):
        name = f"player_{s}"
        if s == seat or opponent == "self":
            agents[name] = make_agent(learner, explore, record)
        elif opponent == "rules":
            agents[name] = make_agent(None)
        else:
            agents[name] = None
        if agents[name] is not None:
            agents[name].reset(seed, env.observe(name))

    for name in env.agent_iter():
        obs, _, term, trunc, _ = env.last()
        if term or trunc:
            env.step(None)
            continue
        player = agents[name]
        if player is None:
            env.step(scripted_move(opponent, obs, [i for i in range(52) if obs["action_mask"][i]], rng))
            continue
        action = player.act(obs)
        env.step(action)
        # The same call the harness makes after each of the agent's moves.
        player.learn(obs, action, float(env.rewards[name]), bool(env.terminations[name]))

    final = rules.penalty_scores(env.unwrapped.state)  # moon shots included
    env.close()
    samples = []
    if record:
        for s in range(4):
            player = agents[f"player_{s}"]
            if player is not None and player.experience is not None:
                samples += [(f, -(final[s] - before)) for f, before in player.experience]
    return final[seat], samples


def replay_recording(path: Path) -> list | None:
    """Replay one recorded game and return every player's (features, return) moves.

    The deal is rebuilt from the recorded seed and each recorded card is played in turn. A fresh
    agent rides along in every seat, so its memory and features see exactly what that player saw;
    ``learn`` then records the card the player actually chose. Returns None for a game that did not
    finish or no longer replays (for example, recorded with a different version of the game).
    """
    try:
        with path.open(encoding="utf-8") as handle:
            header = json.loads(handle.readline())
            steps = [json.loads(line) for line in handle if line.strip()]
    except (OSError, ValueError):
        return None
    moves = [
        (player, int(entry["action"]))
        for step in steps
        for player, entry in step["agents"].items()
        if "action" in entry
    ]
    if "seed" not in header or len(moves) != 52:
        return None

    env = make_env(PARAMETERS)
    env.reset(seed=header["seed"])
    riders = {}
    for s in range(4):
        name = f"player_{s}"
        riders[name] = make_agent(None, record=True)
        riders[name].reset(header["seed"], env.observe(name))
    for player, action in moves:
        if env.agent_selection != player:
            env.close()
            return None
        obs = env.observe(player)
        if not obs["action_mask"][action]:
            env.close()
            return None
        riders[player].act(obs)  # updates its memory and computes features for every legal card
        env.step(action)
        riders[player].learn(obs, action, float(env.rewards[player]), bool(env.terminations[player]))
    final = rules.penalty_scores(env.unwrapped.state)
    env.close()
    return [
        (features, -(final[s] - before))
        for s in range(4)
        for features, before in riders[f"player_{s}"].experience
    ]


def load_human_games(folder: Path) -> tuple[list, int, int]:
    """Replay every recording under ``folder``. Returns (moves, games used, games skipped)."""
    samples, used, skipped = [], 0, 0
    for path in sorted(folder.glob("*/local/recording.jsonl")):
        moves = replay_recording(path)
        if moves is None:
            skipped += 1
        else:
            samples += moves
            used += 1
    return samples, used, skipped


def evaluate(model: dict | None, games: int, seed_base: int) -> dict[str, float]:
    """Mean penalty per game (lower is better) against each test opponent, same deals for all."""
    return {
        opp: sum(play_game(seed_base + g, opp, model)[0] for g in range(games)) / games
        for opp in TEST_OPPONENTS
    }


def fit(samples: list, ridge: float, human: list = (), human_weight: float = 1.0):
    """Weighted ridge regression of returns on features. Returns (weights, R^2 on bot games).

    Each move from your recorded games counts ``human_weight`` times as much as a bot-game move.
    """
    X = np.array([f for f, _ in samples] + [f for f, _ in human], dtype=float)
    y = np.array([g for _, g in samples] + [g for _, g in human], dtype=float)
    sample_weight = np.array([1.0] * len(samples) + [human_weight] * len(human))
    Xw = X * sample_weight[:, None]
    w = np.linalg.solve(X.T @ Xw + ridge * np.eye(X.shape[1]), Xw.T @ y)
    bots = slice(0, len(samples))
    residual = y[bots] - X[bots] @ w
    r2 = 1 - residual.var() / y[bots].var()
    return w.tolist(), float(r2)


def summary(result: dict[str, float]) -> str:
    avg = sum(result.values()) / len(result)
    return " ".join(f"{k} {v:5.2f}" for k, v in result.items()) + f" | avg {avg:5.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--iterations", type=int, default=6)
    parser.add_argument("--games", type=int, default=3000, help="training deals per iteration")
    parser.add_argument("--explore", type=float, default=0.1, help="chance of a random move")
    parser.add_argument("--margin", type=float, default=0.5, help="override margin while training")
    parser.add_argument("--keep", type=int, default=3, help="iterations of data to fit on")
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--test-games", type=int, default=400, help="test deals per opponent")
    parser.add_argument("--out", default=str(A.MODEL_PATH))
    parser.add_argument("--human-games", default=str(HUMAN_GAMES), help="recorded games folder")
    parser.add_argument("--human-weight", type=float, default=20.0,
                        help="how many bot-game moves each move from a recorded game counts as")
    args = parser.parse_args()

    started = time.perf_counter()
    human, used, skipped = load_human_games(Path(args.human_games))
    print(f"recorded games: {used} replayed ({len(human)} moves, weight {args.human_weight:g})"
          + (f", {skipped} skipped (unfinished or unreadable)" if skipped else ""))
    rules_only = evaluate(None, args.test_games, 20_000)
    print(f"rules only           {summary(rules_only)}")

    model: dict | None = None
    buffer: list[list] = []
    best: tuple[float, list[float]] | None = None
    for it in range(args.iterations):
        samples = []
        for g in range(args.games):
            seed = 1_000_000 + it * args.games + g
            opponent = TRAIN_OPPONENTS[g % len(TRAIN_OPPONENTS)]
            samples += play_game(seed, opponent, model, explore=args.explore, record=True)[1]
        buffer = (buffer + [samples])[-args.keep:]
        weights, r2 = fit(
            [s for chunk in buffer for s in chunk], args.ridge, human, args.human_weight
        )
        model = {"features": list(A.FEATURE_NAMES), "weights": weights, "margin": args.margin}
        result = evaluate(model, args.test_games, 20_000)
        avg = sum(result.values()) / len(result)
        if best is None or avg < best[0]:
            best = (avg, weights)
        print(f"iteration {it + 1}  R2 {r2:.3f}  {summary(result)}  "
              f"[{len(samples)} moves, {time.perf_counter() - started:.0f}s]")

    # Choose the margin on a second set of deals, then check the choice on a third, fresh set.
    margins = (0.0, 0.25, 0.5, 1.0, 2.0)
    chosen = {}
    for margin in margins:
        candidate = {"features": list(A.FEATURE_NAMES), "weights": best[1], "margin": margin}
        result = evaluate(candidate, args.test_games, 30_000)
        chosen[margin] = sum(result.values()) / len(result)
        print(f"margin {margin:<4}          {summary(result)}")
    margin = min(chosen, key=chosen.get)
    final = {"features": list(A.FEATURE_NAMES), "weights": best[1], "margin": margin}

    fresh_rules = evaluate(None, args.test_games, 40_000)
    fresh_model = evaluate(final, args.test_games, 40_000)
    print(f"\nfresh deals, rules   {summary(fresh_rules)}")
    print(f"fresh deals, learned {summary(fresh_model)}  (margin {margin})")
    gain = sum(fresh_rules.values()) / len(fresh_rules) - sum(fresh_model.values()) / len(fresh_model)
    if gain > 0:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(final, handle, indent=1)
        print(f"saved {args.out}: {gain:.2f} fewer points per game than the rules alone")
    else:
        print("not saved: the learned agent did not beat the rules alone on fresh deals")
    print(f"done in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
