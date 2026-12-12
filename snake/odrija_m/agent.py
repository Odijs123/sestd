"""Turnīra aģents: darbības izvēlas tikai iemācītā Q tabula."""

import json
import sys
from pathlib import Path

SUBMISSION_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(SUBMISSION_DIR))
from snake_env import ACTIONS, basic_features
from qlearn import state_key

AGENT_NAME = "Odrija M Q-learning"
TABLE_PATH = SUBMISSION_DIR / "q_table.json"
_DATA = json.loads(TABLE_PATH.read_text(encoding="utf-8"))
_MODE = _DATA["mode"]
_Q = _DATA["q"]


def act(view) -> int:
    if _MODE == "basic":
        key = "".join(str(value) for value in basic_features(view))
    else:
        key = state_key(view, _MODE)
    values = _Q.get(key, (0.0, 0.0, 0.0))
    return max(ACTIONS, key=lambda action: values[action])
