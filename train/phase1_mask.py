"""Phase 1: Masked-Cell 结构预训练。

随机 mask 15% 格子 -> 三分类重建。数据在线生成（随机合法局面）。
目标收敛：mask 位置三分类准确率 >= 85%。
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from model.agent import GomokuAgent
from data.generator import random_position, mask_cells, mask_indices_priority
from model.transform import to_perspective


class OnlineMaskDataset(Dataset):
    """在线生成随机局面 + mask，无限长度（靠 __len__ 定 epoch 大小）。慢，仅兜底用。"""

    def __init__(self, size, mask_ratio=0.15):
        self.size = size
        self.mask_ratio = mask_ratio
        self.rng = np.random.default_rng()

    def __len__(self):
        return self.size

    def __getitem__(self, _):
        board, _ = random_position(rng=self.rng)
        board = to_perspective(board)         # ISSUE-003：与 Phase 2 输入一致
        flat = board.reshape(-1)
        mask_idx = mask_indices_priority(flat, self.mask_ratio, True, self.rng)
        masked = flat.copy()
        masked[mask_idx] = 3
        return (
            torch.from_numpy(masked.reshape(15, 15).astype(np.int64)),  # [15,15]
            torch.from_numpy(board.astype(np.int64)),                  # 原值标签 [15,15]
            torch.from_numpy(mask_idx),                                # [225] bool
        )


class ShardsMaskDataset(Dataset):
    """从预生成 npz 分片读局面，每次取样在线做随机 mask（每 epoch mask 位置不同 = 无限增强）。

    mask 采用「棋子优先」采样（ISSUE-001 修复）：一半从有子格子抽，一半全盘抽。
    输入做视角归一化（ISSUE-003）：与 Phase 2 输入分布保持一致，
    颜色对 masked-cell 任务无意义，归一化不损失信息。
    """

    def __init__(self, shard_paths, mask_ratio=0.15, mask_token=3,
                 half_from_stones=True, perspective=True):
        boards = [np.load(p)["boards"] for p in shard_paths]
        self.boards = np.concatenate(boards)
        self.mask_ratio = mask_ratio
        self.mask_token = mask_token
        self.half_from_stones = half_from_stones
        self.perspective = perspective

    def __len__(self):
        return len(self.boards)

    def __getitem__(self, i):
        board = self.boards[i]
        if self.perspective:
            board = to_perspective(board)     # ISSUE-003：我方=1，对方=2
        rng = np.random.default_rng()
        flat = board.reshape(-1)
        mask_idx = mask_indices_priority(
            flat, self.mask_ratio, self.half_from_stones, rng)
        masked = flat.copy()
        labels = flat.copy()
        masked[mask_idx] = self.mask_token
        return (
            torch.from_numpy(masked.reshape(15, 15).astype(np.int64)),
            torch.from_numpy(labels.reshape(15, 15).astype(np.int64)),
            torch.from_numpy(mask_idx),
        )


def train_phase1(model, device, steps=50000, batch_size=128, lr=3e-4,
                 log_every=200, save_path="checkpoints/phase1.pt",
                 amp=True, shard_dir=None, mask_ratio=0.15,
                 epochs=None, num_workers=8):
    if shard_dir:
        import glob
        shards = sorted(glob.glob(f"{shard_dir}/*.npz"))
        assert shards, f"no shards in {shard_dir}"
        ds = ShardsMaskDataset(shards, mask_ratio)
        print(f"loaded {len(ds)} boards from {len(shards)} shards")
    else:
        ds = OnlineMaskDataset(steps * batch_size // 8)  # 兜底：在线生成（慢）
    dl = DataLoader(ds, batch_size=batch_size, num_workers=num_workers,
                    shuffle=bool(shard_dir), drop_last=True)

    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    use_amp = amp and device.startswith("cuda")

    step, running_loss, running_acc = 0, 0.0, 0.0
    running_acc_ne, running_has_ne = 0.0, 0
    while step < steps:
        for masked, target, mask_idx in dl:   # dataset 耗尽则重新开始下一轮（mask 每轮重采）
            masked, target, mask_idx = masked.to(device), target.to(device), mask_idx.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                _, _, cell_logits = model(masked)                   # [B,225,3]
                logits = cell_logits[mask_idx]                      # 只算被mask位置
                labels = target.reshape(-1, 225)[mask_idx]
                loss = F.cross_entropy(logits, labels)

            opt.zero_grad()
            loss.backward()
            opt.step()

            pred = logits.argmax(-1)
            running_loss += loss.item()
            running_acc += (pred == labels).float().mean().item()
            # ISSUE-001: 真实指标 —— 只看非空格子（随机猜为 0.5）
            ne = labels != 0
            if ne.any():
                running_acc_ne += (pred[ne] == labels[ne]).float().mean().item()
            running_has_ne += 1
            step += 1
            if step % log_every == 0:
                acc_ne = running_acc_ne / max(running_has_ne, 1)
                print(f"step {step}: loss={running_loss/log_every:.4f} "
                      f"acc={running_acc/log_every:.4f} acc_nonempty={acc_ne:.4f}")
                running_loss = running_acc = running_acc_ne = 0.0
                running_has_ne = 0
            if step >= steps:
                break

    torch.save(model.state_dict(), save_path)
    print(f"saved -> {save_path}")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GomokuAgent()
    print(f"params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")
    train_phase1(model, device)
