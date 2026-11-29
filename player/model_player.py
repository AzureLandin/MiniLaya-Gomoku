"""模型直出对手：board -> 视角归一化 -> policy argmax / 采样。"""
import torch

from game.constants import BOARD_SIZE
from model.transform import encode
from .base import Player


class ModelPlayer(Player):
    name = "model"

    def __init__(self, model, device, temperature=0.0, color=None):
        super().__init__(color)
        self.model = model
        self.device = device
        self.temperature = temperature

    def choose(self, state):
        board, legal = encode(state)
        board = board.to(self.device)
        legal = legal.to(self.device)
        with torch.no_grad():
            logits, _, _ = self.model(board, legal_mask=legal)
        if self.temperature == 0:
            idx = int(logits.argmax(-1).item())
        else:
            probs = torch.softmax(logits / self.temperature, dim=-1)
            idx = int(torch.multinomial(probs[0], 1).item())
        return divmod(idx, BOARD_SIZE)
