"""训练数据集加载、8 重对称增强与 npz 分片保存。"""
import numpy as np
import torch
from torch.utils.data import Dataset

from game.rules import BOARD_SIZE
from model.transform import to_perspective


def apply_symmetry(board: np.ndarray, k: int, flip: bool) -> np.ndarray:
    """对 15×15 矩阵做第 (k, flip) 种对称变换（旋转 k×90° + 可选水平翻转）。"""
    out = np.rot90(board, k)
    if flip:
        out = np.fliplr(out)
    return out


class GomokuDataset(Dataset):
    """从 npz 分片加载 Phase 2 训练数据，返回 (board, policy_target, value_target)。"""

    def __init__(self, shard_paths, perspective=True, blend_value=True,
                 value_scale=1000.0, augment=False):
        board_list = []
        policy_list = []
        value_list = []
        eval_list = []
        has_eval = True

        for path in shard_paths:
            shard = np.load(path)
            board_list.append(shard["boards"])
            policy_list.append(shard["policies"])
            value_list.append(shard["values"])
            if "evals" in shard.files:
                eval_list.append(shard["evals"])
            else:
                has_eval = False

        self.boards = np.concatenate(board_list)
        self.policies = np.concatenate(policy_list)
        self.values = np.concatenate(value_list).astype(np.float32)

        # 若分片内保存了引擎原始估值，则将终局胜负 ±1 与过程估值按 1:1 混合
        if blend_value and has_eval and len(eval_list) > 0:
            evals = np.concatenate(eval_list).astype(np.float32)
            self.values = 0.5 * self.values + 0.5 * np.tanh(evals / value_scale)

        self.perspective = perspective
        self.augment = augment

    def __len__(self):
        return len(self.boards)

    def __getitem__(self, idx):
        board = self.boards[idx]
        if self.perspective:
            board = to_perspective(board)

        policy = self.policies[idx]
        if self.augment:
            # 随机选旋转与翻转，并对棋盘和 15×15 策略图同步变换
            k = int(np.random.randint(4))
            flip = bool(np.random.randint(2))
            board = apply_symmetry(board, k, flip)
            policy_2d = policy.reshape(BOARD_SIZE, BOARD_SIZE)
            policy = apply_symmetry(policy_2d, k, flip).reshape(-1)

        board_tensor = torch.from_numpy(board.astype(np.int64))
        policy_tensor = torch.from_numpy(policy.astype(np.float32))
        value_tensor = torch.tensor(self.values[idx], dtype=torch.float32)
        return board_tensor, policy_tensor, value_tensor


def save_shard(path, boards, policies, values, evals=None):
    payload = {
        "boards": np.asarray(boards, dtype=np.int8),
        "policies": np.asarray(policies, dtype=np.float32),
        "values": np.asarray(values, dtype=np.float32),
    }
    if evals is not None:
        payload["evals"] = np.asarray(evals, dtype=np.float32)
    np.savez_compressed(path, **payload)
