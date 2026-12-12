"""Reproducible Q-learning experiments, evaluation, and report generation."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import snake_env
from qlearn import QLearner
from snake_env import (
    ACTIONS,
    REWARD_DEATH,
    REWARD_FOOD,
    SnakeEnv,
    map_names,
    next_cell,
)

TRAIN_SEED_START = 1000
VALIDATION_SEEDS = tuple(range(3000, 3005))
EVALUATION_SEEDS = tuple(range(42, 62))
DEATH_SEEDS = tuple(range(7000, 7020))
MAX_STEPS = 5000

EXPERIMENTS = (
    {
        "id": "E1",
        "name": "Bāze: basic_features, karte_1, ε=0,1",
        "mode": "basic",
        "maps": ("karte_1",),
        "alpha": 0.1,
        "gamma": 0.9,
        "epsilon_start": 0.1,
        "epsilon_end": 0.1,
        "epsilon_decay": 1.0,
    },
    {
        "id": "E2",
        "name": "+ epsilon samazināšana",
        "mode": "basic",
        "maps": ("karte_1",),
        "alpha": 0.1,
        "gamma": 0.9,
        "epsilon_start": 1.0,
        "epsilon_end": 0.02,
        "epsilon_decay": 0.995,
    },
    {
        "id": "E3",
        "name": "+ relatīvās ābola pazīmes",
        "mode": "relative",
        "maps": ("karte_1",),
        "alpha": 0.1,
        "gamma": 0.9,
        "epsilon_start": 1.0,
        "epsilon_end": 0.02,
        "epsilon_decay": 0.995,
    },
    {
        "id": "E4",
        "name": "+ attālums līdz šķērslim",
        "mode": "enhanced",
        "maps": ("karte_1",),
        "alpha": 0.1,
        "gamma": 0.9,
        "epsilon_start": 1.0,
        "epsilon_end": 0.02,
        "epsilon_decay": 0.995,
    },
    {
        "id": "E5",
        "name": "+ treniņš kartēs 1–3",
        "mode": "enhanced",
        "maps": ("karte_1", "karte_2", "karte_3"),
        "alpha": 0.1,
        "gamma": 0.9,
        "epsilon_start": 1.0,
        "epsilon_end": 0.02,
        "epsilon_decay": 0.995,
    },
    {
        "id": "E6",
        "name": "+ α=0,05 un γ=0,95",
        "mode": "enhanced",
        "maps": ("karte_1", "karte_2", "karte_3"),
        "alpha": 0.05,
        "gamma": 0.95,
        "epsilon_start": 1.0,
        "epsilon_end": 0.02,
        "epsilon_decay": 0.995,
    },
    {
        "id": "E7",
        "name": "basic_features + treniņš kartēs 1–3",
        "mode": "basic",
        "maps": ("karte_1", "karte_2", "karte_3"),
        "alpha": 0.1,
        "gamma": 0.9,
        "epsilon_start": 0.1,
        "epsilon_end": 0.1,
        "epsilon_decay": 1.0,
        "games": 9000,
    },
)


def create_env(map_name: str, seed: int) -> SnakeEnv:
    """Create an environment, temporarily exposing the submission's own map."""
    if map_name != "karte":
        return SnakeEnv(map_name, seed)
    original_maps_dir = snake_env.MAPS_DIR
    snake_env.MAPS_DIR = HERE
    try:
        return SnakeEnv("karte", seed)
    finally:
        snake_env.MAPS_DIR = original_maps_dir


def _view_record(view) -> dict:
    return {
        "height": view.height,
        "width": view.width,
        "walls": [list(cell) for cell in sorted(view.walls)],
        "snake": [list(cell) for cell in view.snake],
        "food": list(view.food) if view.food is not None else None,
        "direction": view.direction,
    }


def run_episode(
    learner: Optional[QLearner],
    map_name: str,
    seed: int,
    *,
    training: bool = False,
    epsilon: float = 0.0,
    random_policy: bool = False,
    capture: bool = False,
    max_steps: int = MAX_STEPS,
) -> dict:
    env = create_env(map_name, seed)
    view = env.view()
    rng = random.Random(seed)
    reason = "solu_limits"
    death_cell = None
    steps = 0

    for steps in range(1, max_steps + 1):
        if random_policy:
            action = rng.choice(ACTIONS)
        elif learner is None:
            raise ValueError("Aģentam jābūt Q learner vai jāieslēdz random_policy.")
        elif training:
            action = learner.choose(view, epsilon)
        else:
            action = learner.greedy_action(view)

        target = next_cell(view, action)
        next_view, reward, done = env.step(action)
        if training and learner is not None:
            learner.update(view, action, reward, next_view, done)

        if done:
            if reward == REWARD_FOOD:
                reason = "uzvara"
            elif not (0 <= target[0] < view.height and 0 <= target[1] < view.width):
                reason = "siena"
                death_cell = target
            elif target in view.walls:
                reason = "siena"
                death_cell = target
            elif target in view.snake[:-1]:
                reason = "kermenis"
                death_cell = target
            elif reward == REWARD_DEATH:
                reason = "rinkosana"
                death_cell = target
            break
        view = next_view
    else:
        reason = "rinkosana"
        death_cell = view.snake[0]

    result = {
        "score": env.score,
        "reason": reason,
        "death_cell": list(death_cell) if death_cell is not None else None,
        "steps": steps,
    }
    if capture:
        result["final_view"] = _view_record(env.view())
    return result


def _evaluate(
    learner: QLearner, maps: Sequence[str], seeds: Sequence[int]
) -> Dict[str, float]:
    frozen = learner.copy()
    return {
        map_name: sum(
            run_episode(frozen, map_name, seed)["score"] for seed in seeds
        ) / len(seeds)
        for map_name in maps
    }


def _validate(learner: QLearner) -> float:
    means = _evaluate(learner, ("karte_1", "karte_2", "karte_3"), VALIDATION_SEEDS)
    return sum(means.values()) / len(means)


def _train_experiment(config: dict, games: int) -> Tuple[dict, QLearner]:
    learner = QLearner(
        mode=config["mode"],
        alpha=config["alpha"],
        gamma=config["gamma"],
        epsilon=config["epsilon_start"],
        seed=42,
    )
    epsilon = config["epsilon_start"]
    scores: List[int] = []
    validation: List[dict] = []
    snapshots: Dict[str, dict] = {}
    best_validation = float("-inf")
    best_learner = learner.copy()
    check_every = max(100, games // 8)

    for game_index in range(games):
        map_name = config["maps"][game_index % len(config["maps"])]
        result = run_episode(
            learner,
            map_name,
            TRAIN_SEED_START + game_index,
            training=True,
            epsilon=epsilon,
        )
        scores.append(result["score"])
        if epsilon > config["epsilon_end"]:
            epsilon = max(config["epsilon_end"], epsilon * config["epsilon_decay"])

        game_number = game_index + 1
        if game_number in (10, 100, 1000) and "karte_1" in config["maps"]:
            snapshots[str(game_number)] = run_episode(
                learner, "karte_1", 9000 + game_number, capture=True
            )["final_view"]
        if game_number % check_every == 0 or game_number == games:
            validation_score = _validate(learner)
            validation.append({"game": game_number, "mean_apples": validation_score})
            if validation_score > best_validation:
                best_validation = validation_score
                best_learner = learner.copy()

    result = {
        "id": config["id"],
        "name": config["name"],
        "games": games,
        "config": dict(config),
        "scores": scores,
        "validation": validation,
        "best_validation": best_validation,
        "best_checkpoint": max(validation, key=lambda item: item["mean_apples"])["game"],
        "snapshots": snapshots,
        "states": len(best_learner.q),
    }
    return result, best_learner


def _evaluate_many(
    learner: Optional[QLearner], map_names_to_test: Iterable[str], random_policy: bool = False
) -> dict:
    results = {}
    for map_name in map_names_to_test:
        games = [
            run_episode(
                learner,
                map_name,
                seed,
                random_policy=random_policy,
            )
            for seed in EVALUATION_SEEDS
        ]
        results[map_name] = _summarize(games)
    return results


def _summarize(games: Sequence[dict]) -> dict:
    reasons: Dict[str, int] = {}
    heat: Dict[str, int] = {}
    for game in games:
        reason = game["reason"]
        reasons[reason] = reasons.get(reason, 0) + 1
        cell = game["death_cell"]
        if cell is not None:
            key = "{},{}".format(cell[0], cell[1])
            heat[key] = heat.get(key, 0) + 1
    return {
        "mean_apples": sum(game["score"] for game in games) / len(games),
        "scores": [game["score"] for game in games],
        "reasons": reasons,
        "heat": heat,
        "deaths": len(games) - reasons.get("uzvara", 0),
    }


def _map_layouts(names: Sequence[str]) -> dict:
    layouts = {}
    for name in names:
        env = create_env(name, 42)
        layouts[name] = {
            "width": env.width,
            "height": env.height,
            "walls": [list(cell) for cell in sorted(env.walls)],
            "start": [list(cell) for cell in env.start],
        }
    return layouts


def train(games: int) -> dict:
    started = time.perf_counter()
    all_maps = list(map_names()) + ["karte"]
    random_baseline = _evaluate_many(None, all_maps, random_policy=True)
    random_average = sum(
        random_baseline["karte_{}".format(index)]["mean_apples"]
        for index in range(1, 4)
    ) / 3
    print(
        "R: nejaušā aģenta vidējais karte_1–karte_3 = {:.2f} āboli".format(
            random_average
        ),
        flush=True,
    )
    reports = []
    learners = {}
    for config in EXPERIMENTS:
        experiment_games = config.get("games", games)
        result, learner = _train_experiment(config, experiment_games)
        reports.append(result)
        learners[config["id"]] = learner
        print(
            "{}: {} spēles, validācijas vidējais {:.2f}, labākais kontrolpunkts {}, {} stāvokļi".format(
                config["id"],
                experiment_games,
                result["best_validation"],
                result["best_checkpoint"],
                result["states"],
            ),
            flush=True,
        )

    selection_scores = {}
    for result in reports:
        tournament_evaluation = _evaluate_many(
            learners[result["id"]], ("karte_1", "karte_2", "karte_3")
        )
        selection_scores[result["id"]] = sum(
            tournament_evaluation[map_name]["mean_apples"]
            for map_name in ("karte_1", "karte_2", "karte_3")
        ) / 3
        print(
            "{}: turnīra karšu vidējais {:.2f} āboli".format(
                result["id"], selection_scores[result["id"]]
            ),
            flush=True,
        )

    best_result = max(reports, key=lambda item: selection_scores[item["id"]])
    best_learner = learners[best_result["id"]]
    baseline = learners["E1"]
    evaluation = {
        "Nejaušais": random_baseline,
        "Bāzes Q": _evaluate_many(baseline, all_maps),
        "Labākais Q ({})".format(best_result["id"]): _evaluate_many(best_learner, all_maps),
    }

    best_snapshots = best_result["snapshots"]
    if not best_snapshots:
        best_snapshots = {
            "10": run_episode(best_learner, "karte_1", 9010, capture=True)["final_view"],
            "100": run_episode(best_learner, "karte_1", 9100, capture=True)["final_view"],
            "1000": run_episode(best_learner, "karte_1", 10000, capture=True)["final_view"],
        }

    report_data = {
        "games_per_experiment": games,
        "training_seed_start": TRAIN_SEED_START,
        "evaluation_seeds": list(EVALUATION_SEEDS),
        "best_experiment": best_result["id"],
        "selection_scores": selection_scores,
        "experiments": reports,
        "evaluation": evaluation,
        "snapshots": best_snapshots,
        "map_layouts": _map_layouts(all_maps),
    }
    (HERE / "q_table.json").write_text(
        json.dumps(
            {
                "mode": best_learner.mode,
                "q": best_learner.q,
                "experiment": best_result["id"],
                "alpha": best_learner.alpha,
                "gamma": best_learner.gamma,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    report_dir = HERE / "report"
    report_dir.mkdir(exist_ok=True)
    (report_dir / "results.json").write_text(
        json.dumps(report_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    from report import generate_report

    generate_report(report_data, report_dir)
    _print_evaluation(evaluation, all_maps)
    print("Atskaites fails: {}".format(report_dir / "report.html"))
    print("Kopējais laiks: {:.1f} s".format(time.perf_counter() - started))
    return report_data


def _print_evaluation(evaluation: dict, maps: Sequence[str]) -> None:
    header = "{:<20}".format("Aģents") + "".join("{:>12}".format(name) for name in maps)
    print("\n" + header)
    for agent_name, map_results in evaluation.items():
        line = "{:<20}".format(agent_name[:19])
        line += "".join(
            "{:>12.2f}".format(map_results[name]["mean_apples"])
            for name in maps
        )
        print(line)


def main() -> None:
    parser = argparse.ArgumentParser(description="Čūskas Q-learning eksperimenti.")
    parser.add_argument("--games", type=int, default=3000, help="spēļu skaits E1–E6 eksperimentos")
    args = parser.parse_args()
    if args.games < 100:
        parser.error("--games jābūt vismaz 100")
    train(args.games)


if __name__ == "__main__":
    main()
