"""Phase 1：Masked-Cell 结构预训练（随机遮盖 15% 格子并重建空/黑/白三分类）。"""
import glob

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from data.generator import mask_indices_priority, random_position
from game.rules import BOARD_SIZE, EMPTY
from model.agent import GomokuAgent, count_parameters
from model.transform import to_perspective

MASK_TOKEN = 3
DEFAULT_STEPS = 50000
DEFAULT_BATCH_SIZE = 128
DEFAULT_LR = 3e-4
DEFAULT_MASK_RATIO = 0.15
DEFAULT_NUM_WORKERS = 8


def make_masked_sample(board, mask_ratio=DEFAULT_MASK_RATIO,
                       half_from_stones=True, perspective=True, rng=None):
    """构造单条 Phase 1 训练样本：(被遮盖棋盘, 原始棋盘标签, 遮盖位置布尔掩码)。"""
    if perspective:
        board = to_perspective(board)

    flat = board.reshape(-1)
    mask_idx = mask_indices_priority(flat, mask_ratio, half_from_stones, rng)
    masked_flat = flat.copy()
    masked_flat[mask_idx] = MASK_TOKEN

    masked_board = masked_flat.reshape(BOARD_SIZE, BOARD_SIZE)
    return (
        torch.from_numpy(masked_board.astype(np.int64)),
        torch.from_numpy(board.astype(np.int64)),
        torch.from_numpy(mask_idx),
    )


class OnlineMaskDataset(Dataset):
    """在线生成随机局面并做遮盖，无需提前准备数据分片。"""

    def __init__(self, size, mask_ratio=DEFAULT_MASK_RATIO):
        self.size = size
        self.mask_ratio = mask_ratio

    def __len__(self):
        return self.size

    def __getitem__(self, _):
        rng = np.random.default_rng()
        board, _ = random_position(rng=rng)
        return make_masked_sample(board, self.mask_ratio, True, True, rng)


class ShardsMaskDataset(Dataset):
    """从预生成的 npz 分片读取棋局局面，每次取样在线随机遮盖。"""

    def __init__(self, shard_paths, mask_ratio=DEFAULT_MASK_RATIO,
                 half_from_stones=True, perspective=True):
        boards = [np.load(path)["boards"] for path in shard_paths]
        self.boards = np.concatenate(boards)
        self.mask_ratio = mask_ratio
        self.half_from_stones = half_from_stones
        self.perspective = perspective

    def __len__(self):
        return len(self.boards)

    def __getitem__(self, idx):
        rng = np.random.default_rng()
        return make_masked_sample(
            self.boards[idx],
            self.mask_ratio,
            self.half_from_stones,
            self.perspective,
            rng,
        )


def train_phase1(model, device, steps=DEFAULT_STEPS, batch_size=DEFAULT_BATCH_SIZE,
                 lr=DEFAULT_LR, log_every=200, save_path="checkpoints/phase1.pt",
                 amp=True, shard_dir=None, mask_ratio=DEFAULT_MASK_RATIO,
                 num_workers=DEFAULT_NUM_WORKERS):
    """执行 Phase 1 掩码重建预训练。"""
    if shard_dir:
        shards = sorted(glob.glob(f"{shard_dir}/*.npz"))
        if not shards:
            raise FileNotFoundError(f"目录下未找到分片文件: {shard_dir}")
        dataset = ShardsMaskDataset(shards, mask_ratio=mask_ratio)
        print(f"已加载 {len(dataset)} 个局面（来自 {len(shards)} 个分片）")
    else:
        dataset = OnlineMaskDataset(steps * batch_size, mask_ratio=mask_ratio)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=bool(shard_dir),
        drop_last=True,
    )

    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    use_amp = amp and device.startswith("cuda")

    step = 0
    running_loss = 0.0
    running_acc = 0.0
    running_stone_acc = 0.0
    stone_batches = 0

    while step < steps:
        for masked, target, mask_idx in dataloader:
            masked = masked.to(device)
            target = target.to(device)
            mask_idx = mask_idx.to(device)

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                _, _, cell_logits = model(masked)
                masked_logits = cell_logits[mask_idx]
                masked_labels = target.reshape(-1, BOARD_SIZE * BOARD_SIZE)[mask_idx]
                loss = F.cross_entropy(masked_logits, masked_labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            pred = masked_logits.argmax(dim=-1)
            running_loss += loss.item()
            running_acc += (pred == masked_labels).float().mean().item()

            # 单独统计有棋子格子的重建准确率，防止大量空格子掩盖真实学习效果
            nonempty = masked_labels != EMPTY
            if nonempty.any():
                running_stone_acc += (pred[nonempty] == masked_labels[nonempty]).float().mean().item()
                stone_batches += 1

            step += 1
            if step % log_every == 0:
                avg_loss = running_loss / log_every
                avg_acc = running_acc / log_every
                avg_stone_acc = running_stone_acc / max(stone_batches, 1)
                print(
                    f"step {step}: loss={avg_loss:.4f} "
                    f"acc={avg_acc:.4f} acc_nonempty={avg_stone_acc:.4f}"
                )
                running_loss = 0.0
                running_acc = 0.0
                running_stone_acc = 0.0
                stone_batches = 0

            if step >= steps:
                break

    torch.save(model.state_dict(), save_path)
    print(f"模型已保存至 {save_path}")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GomokuAgent()
    print(f"模型参数量: {count_parameters(model) / 1e6:.2f}M")
    train_phase1(model, device)
