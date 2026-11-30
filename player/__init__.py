"""AI 走子策略导出，统一提供 choose(game) 接口。"""
from player.players import (
    HeuristicPlayer,
    MCTSPlayer,
    ModelPlayer,
    RandomPlayer,
)

__all__ = [
    "RandomPlayer",
    "HeuristicPlayer",
    "ModelPlayer",
    "MCTSPlayer",
]
