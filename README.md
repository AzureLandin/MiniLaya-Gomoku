# MiniLaya-Gomoku

基于决策型模型（非自回归 encoder + typed-decision 头，仿 Laya 架构）的五子棋自主决策 Agent。

## 结构

```
├── game/       规则层：常量、胜负/禁手/合法点、GameState、Game（唯一真源，无 torch）
├── player/     走子协议：模型直出 / MCTS / 启发式 / 随机 / 人，统一 choose(state)
├── env/        仅剩终端文本渲染（棋盘与禁手已迁入 game/）
├── model/      8层 Transformer encoder + policy/value/mask 三头 + transform（输入契约）
├── data/       数据管线：随机局面生成、npz 分片、Rapfi 引擎蒸馏自对弈
├── train/      Phase1 masked-cell 预训练 → Phase2 决策蒸馏（KL+CE+value MSE）
├── eval/       对弈评估（模型 vs 随机/启发式）与指标
├── mcts/       推理端 PUCT MCTS 增强
├── configs/    默认训练配置
├── tests/      规则回归、环境与禁手单测
├── scripts/    人机对弈与对局预览（脚手架，见 INDEX.md；网页静态资源在 scripts/web/）
├── docs/       ISSUES / EXPERIMENTS / RAPFI 记录
└── checkpoints/ 模型权重（git 忽略，另行分发）
```

引擎与模型/前端的边界：`game/` 只依赖 numpy，不 import torch、不进 HTTP；
`player/` 只读 `GameState` 并返回落子点；网页服务只转发请求，页面是独立静态文件。
胜负与合法性只在 `game.rules` 里实现一次。

## 快速开始

```bash
pip install -r requirements.txt
python tests/test_board.py          # 环境单测
python tests/test_forbidden.py      # 禁手单测
python train/phase1_mask.py         # Phase 1 预训练
python train/phase2_decision.py     # Phase 2 决策预训练（需 data/shards/*.npz）
```

## 人机对弈

```bash
# 终端文本棋盘
python scripts/play_human.py --ckpt checkpoints/phase2_mixed_aug_20261109.pt \
    --human black --mcts 200 --no-forbidden

# 网页棋盘（浏览器打开 http://127.0.0.1:8000/）
python scripts/web_play.py --ckpt checkpoints/phase2_mixed_aug_20261109.pt \
    --mcts 200 --no-forbidden --port 8000
```

输入坐标 `行 列`（0–14），`u` 悔棋、`q` 认输；`--mcts 0` 为模型直出。

## 模型权重

训练好的 Phase 2 权重托管在 Hugging Face：<https://huggingface.co/Azure1113/MiniLaya-Gomoku>

- `phase2_mixed_aug_20261109.pt`：当前基座（等比例混合深度 + 对称增强）
- `phase2_tactical_aug_20261109.pt`：战术过采样版（已验证无优势）
- `phase2_tactical_control_20261110.pt`：无过采样对照版

权重文件不入库（`.gitignore` 排除），用 `huggingface_hub` 或浏览器下载后放到 `checkpoints/`。

## 许可证

代码与模型权重均采用 [CC BY-NC 4.0](LICENSE)：仅限非商业使用，使用时需署名 AzureLandin；商业用途需另行取得授权。

## 训练路线与基座

混合教师深度（6/8/10/12 各 80k）等比例增强数据训练，当前基座
`phase2_mixed_aug_20261109.pt`（选定依据见 `docs/EXPERIMENTS.md`、
`docs/ISSUES.md` ISSUE-007）。战术过采样实验已证明无棋力优势。

详细方案与全部实验记录见 `docs/EXPERIMENTS.md`；文件清单见 `INDEX.md`。
接手/交接说明见 `docs/HANDOFF.md`（含远端状态、待办与工作约定）。
