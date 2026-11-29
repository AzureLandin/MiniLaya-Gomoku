"""Phase 2: 决策预训练（蒸馏 + 行为克隆 + value 回归）。

Loss = alpha * KL(teacher || student_policy) + beta * MSE(value) + gamma * mask_aux
棋谱数据无 teacher 分布时退化为 CE(one-hot)。
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model.agent import GomokuAgent
from data.dataset import GomokuDataset
from game.constants import BOARD_SIZE, EMPTY

ALPHA, BETA, GAMMA = 1.0, 0.5, 0.1


def compute_legal_mask(boards):
    """boards: [B,15,15] tensor -> [B,225] bool（已占位置非法；禁手mask暂略，由环境补）"""
    # TODO: 集成禁手判定（当前方为黑时）
    return (boards.reshape(-1, BOARD_SIZE * BOARD_SIZE) == EMPTY)


def decision_loss(model, boards, policies, values, device,
                  alpha=ALPHA, beta=BETA, gamma=GAMMA, aux_mask_ratio=0.05):
    boards = boards.to(device)
    policies = policies.to(device)
    values = values.to(device)
    legal = compute_legal_mask(boards)

    policy_logits, value_pred, cell_logits = model(boards, legal_mask=legal)

    # policy: 若 policy_target 是分布(和≈1)用KL，one-hot 用 CE（KL等价）
    logp = F.log_softmax(policy_logits, dim=-1)
    policy_loss = F.kl_div(logp, policies.clamp_min(1e-8), reduction="batchmean")

    # value
    value_loss = F.mse_loss(value_pred, values)

    # 辅助 masked-cell（训练时随机 mask 少量格子，防Phase1遗忘）
    aux_loss = torch.tensor(0.0, device=device)
    if gamma > 0:
        # 注意：这里 boards 是未mask的原始输入；若要做aux需重新前向mask版，暂先留0
        pass

    return alpha * policy_loss + beta * value_loss + gamma * aux_loss, {
        "policy": policy_loss.item(), "value": value_loss.item(),
    }


def train_phase2(model, shard_paths, device, epochs=5, batch_size=256, lr=1e-4,
                 save_path="checkpoints/phase2.pt", amp=True, log_every=100,
                 augment=False):
    ds = GomokuDataset(shard_paths, augment=augment)
    print(f"dataset: {len(ds)} positions, blended value = {ds.values.mean():.3f}±{ds.values.std():.3f}")
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=8, drop_last=True)

    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    use_amp = amp and device.startswith("cuda")

    for ep in range(epochs):
        run_policy = run_value = 0.0
        n = 0
        for boards, policies, values, _src in dl:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss, parts = decision_loss(model, boards, policies, values, device)
            opt.zero_grad()
            loss.backward()
            opt.step()
            run_policy += parts["policy"]
            run_value += parts["value"]
            n += 1
            if n % log_every == 0:
                print(f"epoch {ep} step {n}: policy={run_policy/n:.4f} "
                      f"value={run_value/n:.4f}", flush=True)
        print(f"epoch {ep} done: policy={run_policy/max(n,1):.4f} "
              f"value={run_value/max(n,1):.4f}", flush=True)
        torch.save(model.state_dict(), save_path)
    print(f"saved -> {save_path}")


if __name__ == "__main__":
    import glob
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GomokuAgent()
    ckpt = "checkpoints/phase1_selfplay.pt"
    try:
        model.load_state_dict(torch.load(ckpt, map_location=device))
        print(f"loaded {ckpt}")
    except FileNotFoundError:
        print("no phase1 ckpt, training from scratch")
    shards = sorted(glob.glob("data/shards/selfplay_v2/*.npz"))
    train_phase2(model, shards, device, epochs=8)
