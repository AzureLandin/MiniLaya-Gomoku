"""统一数据格式 + Dataset/DataLoader。

样本格式：
  board[15,15] int8        0=空 1=黑 2=白（存储时不含 MASK，训练时在线 mask）
  policy_target[225] float 蒸馏分布或 one-hot
  value_target float       [-1,1]
  source int               0=棋谱 1=引擎蒸馏 2=self-play
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from env.board import BLACK, WHITE, EMPTY

SOURCE_GAME, SOURCE_ENGINE, SOURCE_SELFPLAY = 0, 1, 2


def side_to_move(board: np.ndarray) -> int:
    """由子数推断行棋方：黑先，双方交替，黑子数 = 白子数则为黑方走。"""
    n_black = int((board == BLACK).sum())
    n_white = int((board == WHITE).sum())
    return BLACK if n_black == n_white else WHITE


def to_perspective(board: np.ndarray, player: int = None) -> np.ndarray:
    """视角归一化（ISSUE-003）：把棋盘转成「我方=1，对方=2」。

    - 黑方走：保持不变
    - 白方走：1 与 2 互换
    空点保持 0；MASK(3) 也保持 3。
    """
    if player is None:
        player = side_to_move(board)
    if player == BLACK:
        return board
    out = board.copy()
    out[board == BLACK] = WHITE
    out[board == WHITE] = BLACK
    return out


def apply_symmetry(board: np.ndarray, k: int, flip: bool) -> np.ndarray:
    """8 重对称变换：旋转 k×90° + 可选水平翻转（E5）。

    五子棋胜负与方向无关，同一局面在 8 种对称下价值不变，
    policy 分布只需做同样的空间变换。
    """
    out = np.rot90(board, k)
    if flip:
        out = np.fliplr(out)
    return out


class GomokuDataset(Dataset):
    """从 npz 分片加载的数据集。文件格式：np.savez(shard, boards=..., policies=..., values=..., sources=...)"""

    def __init__(self, shard_paths, perspective=True, blend_value=True,
                 value_scale=1000.0, augment=False):
        """blend_value: value 目标 = 0.5*终局 ±1 + 0.5*tanh(引擎估值/scale)。

        分片若无 evals 字段（旧数据），自动退化为纯终局 ±1。
        """
        self.boards, self.policies, self.values, self.sources = [], [], [], []
        self.evals, self.win_masks = [], []
        has_eval = True
        for p in shard_paths:
            z = np.load(p)
            self.boards.append(z["boards"])
            self.policies.append(z["policies"])
            self.values.append(z["values"])
            self.sources.append(z["sources"])
            if "evals" in z.files:
                self.evals.append(z["evals"])
            else:
                has_eval = False
            self.win_masks.append(z["win_masks"] if "win_masks" in z.files else None)
        self.boards = np.concatenate(self.boards)
        self.policies = np.concatenate(self.policies)
        self.values = np.concatenate(self.values)
        self.sources = np.concatenate(self.sources)
        self.perspective = perspective
        self.value_scale = value_scale
        self.augment = augment      # E5：8 重对称增强（仅训练时开启）

        if blend_value and has_eval:
            evals = np.concatenate(self.evals).astype(np.float32)
            self.values = 0.5 * self.values + 0.5 * np.tanh(evals / value_scale)
        self.win_masks = (np.concatenate(self.win_masks)
                          if all(w is not None for w in self.win_masks) else None)

    def __len__(self):
        return len(self.boards)

    def __getitem__(self, i):
        board = self.boards[i]
        if self.perspective:
            board = to_perspective(board)      # ISSUE-003：我方=1，对方=2
        policy = self.policies[i]
        if self.augment:
            # E5：随机 8 重对称，棋盘与 policy 同步变换，value 不变
            k = int(np.random.randint(4))
            flip = bool(np.random.randint(2))
            board = apply_symmetry(board, k, flip)
            policy = apply_symmetry(policy.reshape(15, 15), k, flip).reshape(-1)
        return (
            torch.from_numpy(board.astype(np.int64)),
            torch.from_numpy(policy.astype(np.float32)),
            torch.tensor(self.values[i], dtype=torch.float32),
            torch.tensor(self.sources[i], dtype=torch.int64),
        )


def save_shard(path, boards, policies, values, sources):
    np.savez_compressed(
        path,
        boards=np.asarray(boards, dtype=np.int8),
        policies=np.asarray(policies, dtype=np.float32),
        values=np.asarray(values, dtype=np.float32),
        sources=np.asarray(sources, dtype=np.int64),
    )
