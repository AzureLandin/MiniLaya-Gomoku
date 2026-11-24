# 代码索引 —— MiniLaya-Gomoku

> 跟踪项目内所有代码文件的位置与作用。**新增文件（尤其临时/脚手架文件）必须先经用户同意，并在此登记。**

## 正式代码

### game/ —— 规则层（引擎核心）

> 分层约定：`game/` 只依赖 numpy，**不 import torch、不进 HTTP**。
> 模型、数据、评估、MCTS、前端都只能经由这里的公开 API 与棋局交互。

| 文件 | 作用 | 状态 |
|---|---|---|
| `game/__init__.py` | 包标记 + 分层约定 | ✅ 完成 |
| `game/constants.py` | `BOARD_SIZE`/`EMPTY`/`BLACK`/`WHITE`/`DIRS`，全项目唯一真源 | ✅ 完成 |
| `game/forbidden.py` | 黑方禁手：长连/四四/三三（模拟落子几何判定） | ✅ 完成（6 项单测过） |
| `game/rules.py` | `check_win`/`move_is_legal`/`legal_moves`/`legal_mask`/`opponent`；胜负与合法性唯一实现 | ✅ 完成 |
| `game/state.py` | `GameState` 局面值对象（落子返回新状态）+ `MoveResult` 失败原因 | ✅ 完成 |
| `game/game.py` | `Game` 对局门面：回合推进、悔棋、`result()`、`snapshot()` | ✅ 完成 |

### env/ —— 环境（已降级为兼容层）

| 文件 | 作用 | 状态 |
|---|---|---|
| `env/__init__.py` | 包标记 | ✅ 完成 |
| `env/board.py` | **兼容层**：重新导出 `BOARD_SIZE/EMPTY/BLACK/WHITE`，`GomokuBoard` = `game.Game` 子类；旧导入路径仍可用 | 🟡 待删除（step 2 后清） |
| `env/forbidden.py` | **兼容层**：重新导出 `game.forbidden` 的禁手函数 | 🟡 待删除（step 2 后清） |
| `env/render.py` | 终端文本棋盘（可用）；render_image 图片渲染（视觉扩展预留，未实现） | 🟡 部分 |

### model/ —— 模型

| 文件 | 作用 | 状态 |
|---|---|---|
| `model/__init__.py` | 包标记 | ✅ 完成 |
| `model/encoder.py` | 输入编码（格子/行列轴/类型 embedding + CLS）+ 8层 pre-LN Transformer encoder | ✅ 完成（前向验证过） |
| `model/heads.py` | policy(512→256→225)、value(512→256→1→tanh)、mask重建(512→256→3) 三个头 | ✅ 完成 |
| `model/agent.py` | GomokuAgent 封装：forward(board, legal_mask) → (policy, value, cell_logits)；act() 推理；参数量 25.69M | ✅ 完成（冒烟过） |

### data/ —— 数据管线

| 文件 | 作用 | 状态 |
|---|---|---|
| `data/__init__.py` | 包标记 | ✅ 完成 |
| `data/generator.py` | 随机合法局面生成（random_position）、mask_cells 均匀mask、mask_indices_priority 棋子优先mask（ISSUE-001修复） | ✅ 完成 |
| `data/dataset.py` | GomokuDataset（npz 分片加载、四元组样本）+ save_shard 写分片 | ✅ 完成 |
| `data/teacher.py` | Rapfi 常驻进程与自对弈；深度配置一致性检查、逐次清表和超时失败处理；记录日志报告的搜索深度与耗时 | 🟡 深度混合数据生成中，协议及复现性仍需继续核验 |
| `data/pregen.py` | 随机局面 / Rapfi 自对弈分片；深度模式记录深度上限、报告深度、耗时与开局标识，拒绝覆盖已有分片并跳过未完成对局；`win_points` 成五标签走 `game.rules` | 🟡 深度混合首批生成中，见 docs/EXPERIMENTS.md |

### train/ —— 训练

| 文件 | 作用 | 状态 |
|---|---|---|
| `train/__init__.py` | 包标记 | ✅ 完成 |
| `train/phase1_mask.py` | Phase1 masked-cell 预训练：ShardsMaskDataset（棋子优先mask）/ OnlineMaskDataset 兜底；bf16训练循环；日志含 acc/acc_nonempty | ✅ 完成（ISSUE-001修复后位于远端训练中） |
| `train/phase2_decision.py` | Phase2 决策预训练：KL蒸馏+CE+value MSE，legal mask，aux 项留了口子 | 🟡 骨架（aux mask 项未接、禁手mask未集成） |

### eval/ —— 评估

| 文件 | 作用 | 状态 |
|---|---|---|
| `eval/__init__.py` | 包标记 | ✅ 完成 |
| `eval/arena.py` | 对弈评估：model vs random/启发式；model_move、play_match（胜负判定走 `game.rules`） | ✅ 完成 |
| `eval/metrics.py` | top1_agreement、value_mse 指标 | ✅ 完成 |

### mcts/ —— 推理端搜索

| 文件 | 作用 | 状态 |
|---|---|---|
| `mcts/__init__.py` | 包标记 | ✅ 完成 |
| `mcts/search.py` | PUCT MCTS：惰性子节点、leaf 用模型 value 评估、根节点用含禁手合法掩码；成五判定走 `game.rules`；`search()` / `best_move()` | ✅ 完成（200模拟≈1.2s/步） |

### configs/

| 文件 | 作用 | 状态 |
|---|---|---|
| `configs/default.yaml` | 全量默认配置（模型/环境/数据/Phase1-2/MCTS/评估） | ✅ 完成 |

### tests/

| 文件 | 作用 | 状态 |
|---|---|---|
| `tests/test_board.py` | 环境单测：胜负/undo/legal_mask（5项，全过；现测试兼容层 `GomokuBoard`） | ✅ 完成 |
| `tests/test_forbidden.py` | 禁手单测：长连/四四/三三/死三/五连优先/正常点（6项，全过） | ✅ 完成 |
| `tests/test_rules.py` | 规则层回归：黄金轨迹 sha1（重构前基线）、check_win/legal_moves 对齐冻结 oracle、Game 流程与悔棋、快照（16项，全过） | ✅ 完成 |

### docs/

| 文件 | 作用 |
|---|---|
| `docs/ISSUES.md` | 问题记录：现象/根因/解决方案（ISSUE-001~008；ISSUE-008 为引擎分层重构） |
| `docs/RAPFI.md` | Rapfi 接入记录：版本、远端机器、协议、YXNBEST 不可用于标签的实测结论、性能数据 |
| `docs/EXPERIMENTS.md` | 规则学习递进方案（P0-P3）与实验组设计（E1-E7） |

### 根目录

| 文件 | 作用 |
|---|---|
| `requirements.txt` | 依赖清单（torch/numpy/tqdm/pyyaml/matplotlib/tensorboard/Pillow） |
| `README.md` | 项目说明与快速开始 |
| `INDEX.md` | 本文件 |
| `run_phase1.sh` | 远端启动 Phase 1 训练脚本（仅远端 `/root/gomoku`，本地无） |

## 临时/脚手架文件登记

| 文件 | 用途 | 批准时间 | 清除条件 |
|---|---|---|---|
| `scripts/preview_games.py` | 随机对局预览图：跑几盘随机对局画成 PNG，检查局面结构（ISSUE-002 诊断用） | 2026-11-03（用户明确要求） | ISSUE-002 结论确认、数据生成改造完成后删除 |
| `tests/mcts_match.py`（仅远端） | MCTS 对局评估脚本：模型+MCTS vs 启发式 / vs 直出 | 2026-11-03（MCTS 实现任务内） | MCTS 评估结论确定后并入 `eval/arena.py` 或删除 |
| `scripts/preview_selfplay.py` | 模型自对弈预览图：下一盘棋并把关键帧画成 PNG | 2026-11-04（用户明确要求） | 展示完成后删除 |
| `scripts/play_human.py` | 终端人机对弈：人 vs 选定 checkpoint，支持直接出子或 MCTS、可选禁手、悔棋/认输 | 2026-11-20（用户要求跟模型对打） | 体验完成或并入正式入口后删除 |
| `scripts/web_play.py` | 网页人机对弈：本地 HTTP 服务 + Canvas 棋盘点击落子，支持 MCTS、禁手开关、重开/悔棋 | 2026-11-20（用户要求网页棋盘） | 体验完成或并入正式入口后删除 |

## 环境说明

- 运行环境：`~/miniconda3/envs/qwen-jev/bin/python`（torch 2.6.0+cu124，CUDA 可用）
- GPU：RTX 4060 Laptop 8G（非 4090；batch 已按 8G 调小）
- 测试命令：`~/miniconda3/envs/qwen-jev/bin/python tests/test_board.py`、`tests/test_forbidden.py`

## 图例

- ✅ 完成并验证
- 🟡 部分实现/骨架可跑
- ⬜ 仅占位骨架
