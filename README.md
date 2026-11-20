# MiniLaya-Gomoku

基于决策型模型（非自回归 encoder + typed-decision 头，仿 Laya 架构）的五子棋自主决策 Agent。

## 结构

- `env/` 棋盘环境（落子、胜负、禁手、渲染）
- `model/` encoder 主干 + policy/value/mask 三头
- `data/` 数据管线（随机局面、Gomocup 棋谱、Rapfi/alpha-beta 蒸馏）
- `train/` 三阶段训练：masked-cell 预训练 → 决策预训练 → self-play（可选）
- `eval/` 对弈评估与指标
- `mcts/` 推理端 MCTS 增强
- `configs/` 训练配置

## 快速开始

```bash
pip install -r requirements.txt
python tests/test_board.py          # 环境单测
python train/phase1_mask.py         # Phase 1 预训练
python train/phase2_decision.py     # Phase 2 决策预训练（需先准备 data/shards/*.npz）
```

详细方案见 plan 文档。
