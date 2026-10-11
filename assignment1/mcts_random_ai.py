"""Random-rollout UCT research adapter; requires sibling mcts_ai.py."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("_r1_uct_core", Path(__file__).with_name("mcts_ai.py"))
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
NAME = "R1-UCT-Random"


class GomokuAI(_module.GomokuAI):
    def __init__(self, player_id, board_size, win_length, **kwargs):
        kwargs["rollout_policy"] = "random"
        super().__init__(player_id, board_size, win_length, **kwargs)
