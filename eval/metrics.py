"""离线评估指标：策略 top-1 一致率与局面估值均方误差（MSE）。"""
import torch
import torch.nn.functional as F


def top1_agreement(model, dataloader, device):
    """计算模型预测的最佳落子与标签首选动作一致的比例。"""
    model.eval()
    agree_count = 0
    total_count = 0
    with torch.no_grad():
        for boards, policies, _ in dataloader:
            boards = boards.to(device)
            policies = policies.to(device)
            logits, _, _ = model(boards)
            matched = logits.argmax(dim=-1) == policies.argmax(dim=-1)
            agree_count += int(matched.sum().item())
            total_count += boards.shape[0]
    return agree_count / max(total_count, 1)


def value_mse(model, dataloader, device):
    """计算模型局面估值预测与标签价值之间的均方误差。"""
    model.eval()
    squared_error = 0.0
    sample_count = 0
    with torch.no_grad():
        for boards, _, values in dataloader:
            boards = boards.to(device)
            values = values.to(device)
            _, value_pred, _ = model(boards)
            squared_error += F.mse_loss(value_pred, values, reduction="sum").item()
            sample_count += boards.shape[0]
    return squared_error / max(sample_count, 1)
