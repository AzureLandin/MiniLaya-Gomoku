"""MCTS 推理增强对手。"""
from .base import Player
from mcts.search import MCTS


class MCTSPlayer(Player):
    name = "mcts"

    def __init__(self, model, device, n_simulations=200, c_puct=1.5,
                 temperature=0.0, color=None):
        super().__init__(color)
        self.mcts = MCTS(model, device, c_puct=c_puct,
                         n_simulations=n_simulations)
        self.temperature = temperature

    def choose(self, state):
        return self.mcts.best_move(state, temperature=self.temperature)
