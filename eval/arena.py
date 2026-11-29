"""对弈评估：任意两个 Player 对局，返回胜率。

只依赖 game.Game + player.Player，不 import torch、不认识 model。
"""
import numpy as np

from game.constants import BLACK, WHITE
from game.game import Game
from player.base import Player


def play_match(black: Player, white: Player, n_games=100,
               use_forbidden=False, swap_colors=False, opening=None, seed=None):
    """返回 (黑方胜率, 白方胜率, 平局率)。

    swap_colors: 每两局交换双方颜色，抵消先手优势。
    opening:     可选 callable(rng) -> [(row, col), ...]，在 Player 接管前先走。
    """
    rng = np.random.default_rng(seed)
    wins = {BLACK: 0, WHITE: 0}
    draws = 0
    for i in range(n_games):
        p_black, p_white = ((black, white) if (not swap_colors or i % 2 == 0)
                            else (white, black))
        game = Game(use_forbidden=use_forbidden)
        if opening is not None:
            for r, c in opening(rng):
                if game.is_game_over() or not game.play(r, c):
                    break
        while not game.is_game_over():
            player = p_black if game.current_player == BLACK else p_white
            move = player.choose(game.state)
            if move is None or not game.play(*move):
                break          # 走子方给出非法手：本局按未分胜负计
        winner = game.winner
        if winner in (BLACK, WHITE):
            wins[winner] += 1
        else:
            draws += 1
    return wins[BLACK] / n_games, wins[WHITE] / n_games, draws / n_games
