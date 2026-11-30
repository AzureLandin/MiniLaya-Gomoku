"""Phase 2：决策蒸馏训练（策略 KL 散度损失 + 局面估值 MSE 损失）。"""
import glob

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.dataset import GomokuDataset
from game.rules import BOARD_SIZE, EMPTY
from model.agent import GomokuAgent

ALPHA = 1.0
BETA = 0.5
DEFAULT_EPOCHS = 5
DEFAULT_BATCH_SIZE = 128
DEFAULT_LR = 1e-4
DEFAULT_NUM_WORKERS = 8


def compute_legal_mask(boards):
    """根据棋盘空位生成 [B, 225] 合法位置掩码（True 表示可落子）。"""
    return boards.reshape(-1, BOARD_SIZE * BOARD_SIZE) == EMPTY


def decision_loss(model, boards, policies, values, device, alpha=ALPHA, beta=BETA):
    """计算单批样本的决策总损失：alpha * policy_loss + beta * value_loss。"""
    boards = boards.to(device)
    policies = policies.to(device)
    values = values.to(device)
    legal = compute_legal_mask(boards)

    policy_logits, value_pred, _ = model(boards, legal_mask=legal)

    log_probs = F.log_softmax(policy_logits, dim=-1)
    policy_loss = F.kl_div(log_probs, policies.clamp_min(1e-8), reduction="batchmean")
    value_loss = F.mse_loss(value_pred, values)

    total_loss = alpha * policy_loss + beta * value_loss
    metrics = {
        "policy": policy_loss.item(),
        "value": value_loss.item(),
    }
    return total_loss, metrics


def train_phase2(model, shard_paths, device, epochs=DEFAULT_EPOCHS,
                 batch_size=DEFAULT_BATCH_SIZE, lr=DEFAULT_LR,
                 save_path="checkpoints/phase2.pt", amp=True, log_every=100,
                 augment=False, num_workers=DEFAULT_NUM_WORKERS):
    """执行 Phase 2 策略蒸馏与价值回归训练。"""
    dataset = GomokuDataset(shard_paths, augment=augment)
    print(
        f"数据集: {len(dataset)} 局面, "
        f"value 均值={dataset.values.mean():.3f} ± {dataset.values.std():.3f}"
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
    )

    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    use_amp = amp and device.startswith("cuda")

    for epoch in range(epochs):
        total_policy_loss = 0.0
        total_value_loss = 0.0
        n_batches = 0

        for boards, policies, values in dataloader:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss, metrics = decision_loss(model, boards, policies, values, device)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_policy_loss += metrics["policy"]
            total_value_loss += metrics["value"]
            n_batches += 1

            if n_batches % log_every == 0:
                print(
                    f"epoch {epoch} step {n_batches}: "
                    f"policy={total_policy_loss / n_batches:.4f} "
                    f"value={total_value_loss / n_batches:.4f}",
                    flush=True,
                )

        print(
            f"epoch {epoch} 完成: "
            f"policy={total_policy_loss / max(n_batches, 1):.4f} "
            f"value={total_value_loss / max(n_batches, 1):.4f}",
            flush=True,
        )
        torch.save(model.state_dict(), save_path)

    print(f"模型已保存至 {save_path}")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GomokuAgent()
    ckpt = "checkpoints/phase1.pt"
    try:
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        print(f"已加载预训练权重 {ckpt}")
    except FileNotFoundError:
        print("未找到 Phase 1 权重，将从头训练")

    shards = sorted(glob.glob("data/shards/selfplay/*.npz"))
    if not shards:
        raise FileNotFoundError("未找到 Phase 2 训练分片 data/shards/selfplay/*.npz")
    train_phase2(model, shards, device, epochs=8)
