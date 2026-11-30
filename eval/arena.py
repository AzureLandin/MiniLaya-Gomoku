"""自动对弈评估：让两个走子方对战多局并统计胜率。"""
import numpy as np

from game.game import Game
from game.rules import BLACK, WHITE


def play_match(player_a, player_b, n_games=100,
               use_forbidden=False, swap_colors=False, opening=None, seed=None):
    """进行 n_games 局对弈，返回 (player_a 胜率, player_b 胜率, 平局率)。

    swap_colors: 为 True 时奇数局互换黑白先后手，抵消先手优势。
    opening:     可选开局函数 opening(rng)，返回开局落子坐标列表。
    """
    rng = np.random.default_rng(seed)
    wins_a = 0
    wins_b = 0
    draws = 0

    for game_idx in range(n_games):
        # 奇数局互换黑白时，最终胜负仍按传入的 player_a / player_b 归属统计
        swapped = swap_colors and (game_idx % 2 == 1)
        if swapped:
            black_player = player_b
            white_player = player_a
        else:
            black_player = player_a
            white_player = player_b

        game = Game(use_forbidden=use_forbidden)
        if opening is not None:
            for row, col in opening(rng):
                if game.is_over() or not game.play(row, col):
                    break

        while not game.is_over():
            if game.current_player == BLACK:
                current_player = black_player
            else:
                current_player = white_player

            move = current_player.choose(game)
            if move is None:
                break
            if not game.play(move[0], move[1]):
                break

        if game.winner == BLACK:
            if swapped:
                wins_b += 1
            else:
                wins_a += 1
        elif game.winner == WHITE:
            if swapped:
                wins_a += 1
            else:
                wins_b += 1
        else:
            draws += 1

    return wins_a / n_games, wins_b / n_games, draws / n_games
