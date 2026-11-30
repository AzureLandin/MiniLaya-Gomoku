# MiniLaya-Gomoku

基于决策型模型（非自回归 Transformer Encoder + Typed-Decision 头，仿 Laya 架构）的 15×15 五子棋自主决策 Agent。

## 目录结构

```
├── game/       规则层：基础规则(rules.py)、黑方禁手(forbidden.py)、唯一对局类 Game 与文本渲染(game.py)
├── player/     走子策略(players.py)：RandomPlayer / HeuristicPlayer / ModelPlayer / MCTSPlayer
├── model/      8层 Pre-LN Transformer Encoder + Policy/Value/Mask 三头 + 输入变换
├── mcts/       推理端 PUCT 蒙特卡洛树搜索
├── data/       数据管线：随机合法局面、npz 分片读写、Rapfi 引擎自对弈蒸馏
├── train/      Phase 1 掩码重建预训练 + Phase 2 策略蒸馏与价值回归训练
├── eval/       自动对弈评估与离线指标（top-1 一致率、value MSE）
├── scripts/    人机对弈入口（终端 play_human.py + Flask 网页后端 web_play.py）
│   └── web/    网页棋盘静态资源（index.html / app.js / style.css）
└── checkpoints/ 模型权重目录（git 忽略，另行分发）
```

架构边界：`game/` 仅依赖 `numpy`，不依赖 `torch` 或 Web 框架；`player/players.py` 统一实现 `choose(game)` 接口；`scripts/web_play.py` 基于 Flask 平铺静态页面与 JSON API。

## 环境安装与训练

```bash
pip install -r requirements.txt
python train/phase1_mask.py         # Phase 1 掩码重建预训练
python train/phase2_decision.py     # Phase 2 决策蒸馏训练（需 data/shards/selfplay/*.npz）
```

## 人机对弈

```bash
# 终端文本棋盘
python scripts/play_human.py --ckpt checkpoints/phase2_mixed_aug_20261109.pt \
    --human black --mcts 200 --no-forbidden

# Flask 网页棋盘（浏览器打开 http://127.0.0.1:8000/）
python scripts/web_play.py --ckpt checkpoints/phase2_mixed_aug_20261109.pt \
    --mcts 200 --no-forbidden --port 8000
```

终端对弈输入格式为 `行 列`（0–14），`u` 悔棋、`q` 认输；`--mcts 0` 表示模型直接落子。

## 模型权重

训练好的 Phase 2 权重托管在 Hugging Face：<https://huggingface.co/Azure1113/MiniLaya-Gomoku>

- `phase2_mixed_aug_20261109.pt`：当前基座（等比例混合深度 + 对称增强）
- `phase2_tactical_aug_20261109.pt`：战术过采样版
- `phase2_tactical_control_20261110.pt`：无过采样对照版

权重文件不入库（`.gitignore` 排除），下载后放到 `checkpoints/` 目录即可运行。

## 许可证

代码与模型权重均采用 [CC BY-NC 4.0](LICENSE)：仅限非商业使用，使用时需署名 AzureLandin；商业用途需另行取得授权。
