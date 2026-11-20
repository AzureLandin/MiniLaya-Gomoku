"""Phase 3 (可选): Self-play 价值迭代。

模型自对弈 -> 终局结果回标 value -> 微调。
不做训练端 MCTS（成本过高）。
"""


def self_play_game(model, device, temperature=1.0, max_moves=225):
    """模型自对弈一局，返回 [(board, current_player)] 轨迹 + winner。"""
    raise NotImplementedError


def train_phase3(model, device, games=500, lr=1e-5,
                 save_path="checkpoints/phase3.pt"):
    raise NotImplementedError
