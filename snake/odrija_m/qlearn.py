"""Q-learning helpers and compact, rotation-relative state features."""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snake_env import ACTIONS, DIRECTIONS, View, basic_features, is_deadly

StateKey = str


def _distance_bucket(distance: int) -> str:
    if distance == 0:
        return "0"
    band = 1 if abs(distance) <= 3 else 2 if abs(distance) <= 7 else 3
    return ("+" if distance > 0 else "-") + str(band)


def state_key(view: View, mode: str = "enhanced") -> StateKey:
    """Make a compact key; local obstacle distances are features, not a path."""
    basic = basic_features(view)
    if mode == "basic":
        return "".join(str(value) for value in basic)

    (head_row, head_col) = view.snake[0]
    if view.food is None:
        forward_food = side_food = 0
    else:
        food_row, food_col = view.food
        row_delta, col_delta = food_row - head_row, food_col - head_col
        forward = DIRECTIONS[view.direction]
        right = DIRECTIONS[(view.direction + 1) % 4]
        forward_food = row_delta * forward[0] + col_delta * forward[1]
        side_food = row_delta * right[0] + col_delta * right[1]

    free_cells = max(1, view.height * view.width - len(view.walls))
    length_ratio = len(view.snake) / free_cells
    length_bucket = min(3, int(length_ratio * 8))
    relative = (
        "".join(str(value) for value in basic[:3])
        + _distance_bucket(forward_food)
        + _distance_bucket(side_food)
        + str(length_bucket)
    )
    if mode == "relative":
        return relative
    if mode != "enhanced":
        raise ValueError("Nezināms pazīmju režīms: {!r}".format(mode))

    clearances = []
    turns = (0, 1, -1)
    for turn in turns:
        direction = DIRECTIONS[(view.direction + turn) % 4]
        clearance = 4
        for distance in range(1, 5):
            cell = (
                head_row + direction[0] * distance,
                head_col + direction[1] * distance,
            )
            if is_deadly(view, cell):
                clearance = distance - 1
                break
        clearances.append(str(clearance))
    return relative + "|" + "".join(clearances)


class QLearner:
    def __init__(
        self,
        mode: str = "enhanced",
        alpha: float = 0.1,
        gamma: float = 0.9,
        epsilon: float = 1.0,
        seed: int = 42,
        table: Optional[Dict[StateKey, Sequence[float]]] = None,
    ) -> None:
        if mode not in ("basic", "relative", "enhanced"):
            raise ValueError("Nezināms pazīmju režīms: {!r}".format(mode))
        if not 0 < alpha <= 1 or not 0 <= gamma <= 1 or not 0 <= epsilon <= 1:
            raise ValueError("α jābūt (0, 1], bet γ un ε — [0, 1].")
        self.mode = mode
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.random = random.Random(seed)
        self.q: Dict[StateKey, List[float]] = {
            key: [float(value) for value in values]
            for key, values in (table or {}).items()
        }

    def values(self, view: View) -> List[float]:
        return self.q.setdefault(state_key(view, self.mode), [0.0, 0.0, 0.0])

    def choose(self, view: View, epsilon: Optional[float] = None) -> int:
        explore = self.epsilon if epsilon is None else epsilon
        if self.random.random() < explore:
            return self.random.choice(ACTIONS)
        values = self.values(view)
        best = max(values)
        choices = [action for action in ACTIONS if values[action] == best]
        return self.random.choice(choices)

    def greedy_action(self, view: View) -> int:
        values = self.values(view)
        return max(ACTIONS, key=lambda action: values[action])

    def update(
        self,
        view: View,
        action: int,
        reward: float,
        next_view: View,
        done: bool,
    ) -> None:
        if action not in ACTIONS:
            raise ValueError("Nederīga darbība: {!r}".format(action))
        old_values = self.values(view)
        old_value = old_values[action]
        future = 0.0 if done else max(self.values(next_view))
        target = reward + self.gamma * future
        old_values[action] = old_value + self.alpha * (target - old_value)

    def copy(self) -> "QLearner":
        return QLearner(
            mode=self.mode,
            alpha=self.alpha,
            gamma=self.gamma,
            epsilon=self.epsilon,
            seed=42,
            table=self.q,
        )
