"""评估指标：policy top-1 与老师一致率、value MSE/校准、Elo 估计（可选）。"""
import torch
import torch.nn.functional as F


def top1_agreement(model, dataloader, device):
    """policy argmax 与 policy_target argmax 的一致率。"""
    model.eval()
    agree = total = 0
    with torch.no_grad():
        for boards, policies, values, _ in dataloader:
            boards = boards.to(device)
            logits, _, _ = model(boards)
            agree += (logits.argmax(-1) == policies.argmax(-1).to(device)).sum().item()
            total += boards.shape[0]
    return agree / max(total, 1)


def value_mse(model, dataloader, device):
    model.eval()
    se, n = 0.0, 0
    with torch.no_grad():
        for boards, _, values, _ in dataloader:
            boards = boards.to(device)
            _, v, _ = model(boards)
            se += F.mse_loss(v, values.to(device), reduction="sum").item()
            n += boards.shape[0]
    return se / max(n, 1)
