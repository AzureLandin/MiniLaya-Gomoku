# 接手报告（Handoff）

> 面向接手本项目的 Agent / 开发者。写于 **2026-11-30**，基于本地仓库 `c8c0ef4` 与远端 `/root/gomoku` 实测状态。
> 本文只写已核实的事实；未核实的部分明确标为「未定」。

---

## 1. 项目一句话

MiniLaya-Gomoku：15×15 五子棋**决策型模型**（非自回归 Transformer encoder + typed decision 头，仿 Laya 架构）。训练数据来自 Rapfi 引擎蒸馏自对弈（行为克隆），不是人类棋谱。当前阶段：**工程解耦已完成，模型与实验仍在推进**。

## 2. 仓库、发布与身份

| 项目 | 状态 |
|---|---|
| GitHub 代码仓库 | <https://github.com/AzureLandin/MiniLaya-Gomoku>，**PUBLIC**，分支 `main`，最新 commit `c8c0ef4` |
| Hugging Face 权重 | <https://huggingface.co/Azure1113/MiniLaya-Gomoku>，**PUBLIC**，3 个权重 + model card |
| 许可证 | **CC BY-NC 4.0**（代码与权重同一许可）。`Copyright (c) 2026 AzureLandin`。仅限非商业使用，商业用途需另行授权。HF README frontmatter 为 `license: cc-by-nc-4.0` |
| 本地工作目录 | `/home/azure/Documents/Coding/Python/大作业` |
| 远端训练机 | `SNNU_Frp`，工作目录 `/root/gomoku`，DCU；训练前必须 `source /opt/dtk/env.sh` |
| git 身份（全局已配） | `AzureLandin` / `lendingsama@outlook.com` |
| GitHub 账号 | `AzureLandin`（gh CLI 已登录，token 有 repo 权限） |
| HF 账号 | `Azure1113`；本机缓存 token 是 **read-only**（role=read），上传/改仓库需要用户提供写权限 token（用 `openchamber_secret` 接收，不要让用户贴在聊天里） |

注意两个账号名不同，这是正常的：代码在 `AzureLandin`，权重在 `Azure1113`。

## 3. 环境与常用命令

本地 Python：`~/miniconda3/envs/qwen-jev/bin/python`（torch 2.6.0+cu124，numpy 2.4.6；有 RTX 4060 Laptop 8G）。**本地不做大规模训练**。

```bash
# 全套单测（38 项）
cd /home/azure/Documents/Coding/Python/大作业
for t in tests/test_rules.py tests/test_board.py tests/test_forbidden.py \
         tests/test_players.py tests/test_mcts.py; do
  ~/miniconda3/envs/qwen-jev/bin/python $t
done

# 终端人机对弈
python scripts/play_human.py --ckpt checkpoints/phase2_mixed_aug_20261109.pt \
    --human black --mcts 200 --no-forbidden

# 网页人机对弈（本地浏览器打开 http://127.0.0.1:8000/）
python scripts/web_play.py --ckpt checkpoints/phase2_mixed_aug_20261109.pt \
    --mcts 200 --no-forbidden --port 8000
```

远端：`ssh SNNU_Frp` → `cd /root/gomoku && source /opt/dtk/env.sh`；训练入口脚本 `run_phase1.sh`、`run_phase2.sh`、`run_phase2_aug.sh`、`run_phase2_det.sh`。

## 4. 代码结构与依赖边界

```
大作业/
├── game/       规则与对局引擎（只依赖 numpy，不 import torch、不进 HTTP）
│   ├── constants.py   BOARD_SIZE/EMPTY/BLACK/WHITE/DIRS，全项目唯一真源
│   ├── rules.py       check_win / legal_moves / legal_mask / move_is_legal / opponent
│   ├── forbidden.py   黑方禁手（长连/四四/三三，模拟落子几何判定）
│   ├── state.py       GameState（值对象）+ MoveResult（含失败原因）
│   └── game.py        Game（回合推进、undo、result、snapshot）
├── player/     走子协议层：Player.choose(GameState) -> (row, col)
│   ├── base.py / model_player.py / mcts_player.py
│   ├── heuristic_player.py / random_player.py / human_player.py
├── model/      encoder.py / heads.py / agent.py（25.69M）/ transform.py（输入契约）
├── mcts/       search.py（PUCT，节点直接持有 GameState）
├── eval/       arena.py（play_match(Player, Player)）/ metrics.py
├── env/        render.py（只剩终端文本棋盘；render_image 未实现）
├── data/       generator.py / dataset.py / teacher.py / pregen.py
├── train/      phase1_mask.py / phase2_decision.py
├── configs/    default.yaml
├── tests/      5 个测试文件，共 38 项
├── scripts/    play_human.py / web_play.py / preview_games.py / preview_selfplay.py
│   └── web/    index.html / app.js / style.css（静态资源）
├── docs/       ISSUES.md（001~008）/ EXPERIMENTS.md / RAPFI.md / HANDOFF.md
├── INDEX.md    所有文件登记（新增文件必须先登记）
└── checkpoints/  本地 3 个 phase2 权重（git 忽略）
```

**依赖方向（不要打破）**：

```
game/  →（无上层依赖）
model/transform.py → game.constants
player/ → game.state + model.transform
mcts/ → game.state + model.transform
eval/arena.py → game.game + player.base（不 import torch）
scripts/ → game + player + model
```

换模型不要改前端；改规则只改 `game/rules.py`。

## 5. 关键 API 速查

```python
# 引擎
from game.game import Game
from game.state import GameState, MoveResult
g = Game(use_forbidden=False)
g.board                  # int8 [15,15] 实时数组
g.current_player, g.winner, g.move_history
g.state                  # GameState 值对象，供 Player 读取
g.play(r, c)             # -> bool；失败原因在 g.last_reason
g.play_detailed(r, c)    # -> MoveResult(ok, reason, state)
g.legal_moves(), g.legal_mask(), g.is_game_over()
g.undo(plies=1), g.undo_to(player)   # 后者回退到指定玩家待走（人机悔棋）
g.result()               # 'pending'|'black'|'white'|'draw'
g.snapshot()             # 可序列化局面，web API 直接用

# 规则
from game.rules import check_win, legal_moves, legal_mask, move_is_legal, forbidden_mask
check_win(board, r, c)   # 落子后是否成五；空格返回 False

# Player
from player import ModelPlayer, MCTSPlayer, HeuristicPlayer, RandomPlayer, HumanPlayer
mv = player.choose(g.state)   # -> (row, col)

# 对弈评估
from eval.arena import play_match
play_match(black, white, n_games=100, use_forbidden=False,
           swap_colors=True, opening=None, seed=None)
# -> (黑方胜率, 白方胜率, 平局率)

# 模型输入
from model.transform import to_perspective, encode
board_tensor, legal_tensor = encode(state)   # CPU 张量，调用方 .to(device)

# 推理搜索
from mcts.search import MCTS
MCTS(model, device, n_simulations=200).best_move(g.state)
```

`MoveResult.reason` 取值：`ok` / `occupied` / `out_of_bounds` / `forbidden` / `game_over`。

## 6. 规则与对弈协议

- 棋盘 15×15，int8：`0=空 1=黑 2=白`，黑先。
- 禁手：黑方长连 / 四四 / 三三，恰好五连优先不算禁手；白方无禁手。
- **当前禁手语义 = 拒绝落子**（不是判负）。`winner=3` 哨兵值已废弃，全项目无写入点。
- 模型输入做视角归一化：我方=1、对方=2（ISSUE-003）。
- 实验对局默认**无禁手自由规则**，模型直接选点，不用 MCTS；随机三手开局并交换黑白。
- 文档里的"深度 6/8/10/12"指 **Rapfi 教师搜索深度上限**，不是模型推理深度。
- MCTS 节点持有 `GameState`，**树内也走正式规则**（含禁手）。这是 step 2 修掉的旧 bug：此前子树只用 `board == EMPTY` 判合法，黑方可在树内下禁手点。无禁手模式的走子与耗时不变。

## 7. 模型、权重与数据

**模型结构**：8 层 pre-LN Transformer encoder，dim=512、heads=8、ffn=2048；policy 512→256→225，value 512→256→1→tanh，mask 重建 512→256→3。约 25.69M 参数。

**本地 `checkpoints/`（已上传到 HF）**：

| 文件 | 说明 |
|---|---|
| `phase2_mixed_aug_20261109.pt` | **当前基座**。Rapfi 深度上限 6/8/10/12 各 80,000 条，等比例混合 + 旋转/翻转 8 重对称增强 |
| `phase2_tactical_aug_20261109.pt` | 战术局面 3 倍过采样微调版（已证明无优势） |
| `phase2_tactical_control_20261110.pt` | 同配置无过采样对照版 |

**远端 `/root/gomoku/checkpoints/` 另有 8 个历史权重**：`p2_smoke.pt`、`phase1_selfplay.pt`、`phase2_aug.pt`、`phase2_baseline.pt`、`phase2_det.pt`、`phase2_mixed_depth_20261107.pt`、`phase2_mixed_highweighted_aug_20261109.pt`、`phase2_mixed_lowweighted_aug_20261109.pt`（各 99M）。

**远端 `data/shards/`（关键目录）**：

- `phase1/`（18M）：Phase 1 随机局面
- `mixed_depth_20261106_prod1/`（4.5M）、`mixed_depth_20261107_prod2/`（812K）：多深度混合训练分片
- `tactics_eval_20261109/d8/`：战术评估集来源，筛出 1,996 个局面
- `selfplay*`、`det_a/b`、`dn_a/b`、`divtest`、`v2test`、`eval_mixed_20261109` 等诊断/验证分片

`data/pregen.py:win_points()` 可纯规则计算 225 维"立即成五点"标签，已与规则重算核对一致，**供 P2 成五辅助头直接使用**。

## 8. 实验结论与证据（含局限）

### 8.1 基座选择（ISSUE-007）

- 等比例增强 vs 高深度偏重（10/20/30/40%）：**128 局，66:62**，无平局。随机三手开局、交换黑白、无禁手、模型直出。
- 每对对局共用开局，样本不独立；等比例组训练未固定随机种子，不能把差异完全归因于配比。
- 1,400 个筛选局面 top-1 一致率：等比例 / 高深度偏重 = 深度6 49.0/50.3%，深度8 55.6/52.9%，深度10 47.0/49.8%，深度12 47.3/45.9%。
- 此前另一批 40 局高深度偏重 21:19 领先，**未计入**这 128 局。测试集反复使用过，正式比较应换独立开局与测试集。

### 8.2 战术过采样（已否定）

- 同一战术测试集 1,996 局面（depth 8 老师）：基座 59/64 成五、325/331 必堵、top-1 0.5170；战术版 61/64、330/331、0.5215；对照版 60/64、328/331、0.5185。
- 战术版 vs 对照版对弈（seed 20261120，20 开局交换黑白）：**战术 19 胜 21 负**，无优势。
- 结论：表面提升来自继续微调而非加权，**保留等比例增强基座不变**。
- policy loss 战术 1.3481 vs 对照 1.7738 因数据分布不同**不可直接比较**。
- 战术样本定义只覆盖"立即成五 / 唯一必堵点"，不覆盖活四、双威胁。
- 1,996 局面来自相关对局，非独立样本。

### 8.3 其他

- 战术版 vs 启发式 32:8，基座 vs 启发式 27:13（seed 20261117）。
- MCTS 初步：50 次模拟对直出 6:2，平均每步约 0.245 秒；**仅 8 局**。远端网页用 200 模拟约 5 秒/步。
- ISSUE-006：老师标签非确定性；**固定节点数（20000 节点）方案成功**，固定深度失败；置换表必须逐次清空，否则数据退化。

### 8.4 ISSUE-005 已知限制

纯行为克隆有"战术深度盲区"——多步威胁链靠 policy 单独判断不够。当前用 MCTS（P3）缓解；规则辅助头 + 对称增强帮助有限。

## 9. 工程已完成状态

三步都完成并推送：

| commit | 内容 |
|---|---|
| `9c63ee1` | 整理仓库：删除占位死代码与冒烟残留 |
| `82c6296` | step 1：抽出 `game/` 规则层，规则唯一化 |
| `5c830fe` | step 2：统一 Player 协议，前端与模型解耦，删兼容层 |
| `7ba61f9` | 收尾：补 Player/MCTS 单测、统一输入导入、修盘面试探 |
| `ee2d8db` | README 补 HF 权重地址 |
| `c8c0ef4` | CC BY-NC 4.0 LICENSE 与署名 |

**回归保障**：迁移前用旧 `GomokuBoard` 生成 6 条黄金轨迹 sha1（3 个无禁手种子整盘 + 3 个禁手种子 40 手），记录在 `tests/test_rules.py`，迁移后逐手一致。`check_win` / `legal_moves` 对齐冻结的 oracle 实现。全套 38 项单测通过。网页 API、静态资源、MCTS、Player 协议均已冒烟。

## 10. 远端状态（重要，不要误判）

- `/root/gomoku` 是**解耦前的旧代码**：没有 `game/`、`player/` 目录，`env/board.py` 仍是老棋盘类。
- **旧网页服务仍在跑**：PID `2287914`，命令 `python3 scripts/web_play.py --mcts 200 --no-forbidden --port 8000 --host 0.0.0.0`，已运行 9 天以上，占用 8000 端口（父进程 `2287907`）。
- 远端未见有效的 git 版本管理；同步靠手工传文件。
- 本地对 `data/pregen.py`（`win_points` 改用 `check_win`）与 `data/teacher.py`（删除重复 `_is_win`）的改动已用 oracle 验证等价，但**尚未同步到远端**。
- 不要在运行中的训练/服务上直接覆盖文件；同步前先确认空档并停旧服务。

## 11. 待办清单（按优先级）

**P0 — 工程同步**

1. 停掉远端旧网页服务（PID 2287914），把本地 `game/`、`player/`、`model/transform.py`、新 `eval/arena.py`、新 `mcts/search.py`、拆分后的 `scripts/web*` 等传到 `/root/gomoku`，重启网页对弈服务。注意远端 `scripts/` 里可能有本地没有的实验脚本，先比对再覆盖。

**P1 — 训练与实验**

2. **P2 成五辅助头**：在基座上加 225 维二值成五判定头，调 gamma 权重；必须设"无辅助头对照"。`win_masks` 已就绪（`data/pregen.py:win_points()`）。
3. **扩大 MCTS 验证**：此前仅 8 局。用基座跑 ≥32 局，固定搜索模拟次数、规则、开局，注明规模与局限。
4. **基座多种子复核**：128 局是 66:62，训练未固定种子，需重复训练验证差异是否稳定。
5. **真人棋谱来源**（未解决）：RenjuNet 不允许自动抓取；Kaggle `AlphaZeroPyCode` 无真人棋谱；ModelScope `sigmoid/katago-gomoku-distill-2025.5` 格式未核验。核验前不要并入训练。

**P2 — 小清理**

6. `env/render.py:render_image()` 未实现（视觉扩展预留，有意的占位）。
7. `docs/EXPERIMENTS.md` 里多处"进行中"未更新为最终结论；可在合适时统一。
8. `train/phase2_decision.py:20` 仍有"集成禁手判定"TODO，aux mask 项未接（与 P2 辅助头相关）。
9. `BOARD_SIZE=15` 硬编码在约 8 个文件，尺寸不可配；如要改棋盘尺寸需统一到 `game.constants`。

## 12. 给接手 Agent 的工作约定

1. **用中文、简短交流**。
2. **新增文件（尤其临时/脚手架）必须先征得用户同意，并登记到 `INDEX.md`**。
3. **大型训练只放远端 `SNNU_Frp` 的 `/root/gomoku`，不在本机训练**；远端操作前 `source /opt/dtk/env.sh`。
4. 实验对比尽量**固定样本池、开局和先后手**；结果必须注明测试规模与局限，不把相关局面说成独立样本。
5. 外部数据先按内部测试评估；未确认可用性与规则前不并入训练。
6. **不编造数字、结果或引用**；所有结论能追到 `docs/EXPERIMENTS.md` / `docs/ISSUES.md` 或实测。
7. 改规则前先跑 `tests/test_rules.py` 的黄金轨迹；若行为变化是有意的，先明确记录，再重生成基线，不要静默改基线。
8. 不要直接覆盖远端正在运行的服务/训练产物；需要停服务时先告知用户。
9. 提交前确认 `.gitignore` 仍排除 `checkpoints/*.pt`、`data/shards/`、`__pycache__`、日志与预览图。
10. 需要 HF 写权限时用 `openchamber_secret`，不要在聊天里让用户贴 token。

## 13. 已知坑（按踩过的顺序）

- `winner=3`（禁手判负）曾是无写入点的死哨兵，已废弃；禁手现在是"拒绝落子"。
- `check_win` 旧实现在空格上可能误报（整行同色 0），新实现加了空格判断。
- `play()` 旧实现会被 numpy 负索引静默吞掉越界落点，现在显式拒绝。
- MCTS 含禁手模式的行为变化：树内也拒绝禁手（旧版只在根节点拒）。无禁手模式不受影响。
- `HeuristicPlayer` 在 `board.copy()` 上做试探落子，不能改回直接写 `state.board`（有单测守着）。
- 网页服务用 `threading.RLock` 串行化所有请求（含多秒 MCTS），不要去掉锁。
- `to_perspective` 有两条路径：`model.transform` 是真源，`data.dataset` 只是兼容再导出（训练脚本仍可能从后者导入）。
- 基座训练未固定随机种子；模型间小幅胜负差不能稳定归因。
- 战术测试集排除了与混合训练集相同或对称的开局，但 1,996 局面来自相关对局，非独立样本。
- HF 本机缓存 token 是 read-only；上传需要用户提供写权限 token。

## 14. 文件索引

- 代码清单与状态：`INDEX.md`
- 问题记录（现象/根因/解决方案）：`docs/ISSUES.md`（ISSUE-001~008）
- 方案与全部实验记录：`docs/EXPERIMENTS.md`
- Rapfi 接入细节：`docs/RAPFI.md`
- 本文：`docs/HANDOFF.md`

需要快速了解"为什么是这个基座"，先读 ISSUE-007；"为什么否定战术过采样"，读 `EXPERIMENTS.md` 的"战术局面过采样微调"节；"引擎为什么这么分层"，读 ISSUE-008。
