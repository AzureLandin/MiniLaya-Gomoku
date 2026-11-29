"""随机合法走子对手。"""
import numpy as np

from .base import Player


class RandomPlayer(Player):
    name = "random"

    def __init__(self, seed=None, color=None):
        super().__init__(color)
        self.rng = np.random.default_rng(seed)

    def choose(self, state):
        moves = state.legal_moves()
        if not moves:
            return None
        return moves[int(self.rng.integers(len(moves)))]
