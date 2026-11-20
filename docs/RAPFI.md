# Rapfi 引擎接入记录

## 版本与来源

- 仓库：`dotb1ue/rapfi`（GitHub）
- 版本：**250615**（2025-06-15）
- 资产：`Rapfi-engine.7z`（36 MB），内含多平台二进制与 NNUE 权重
- 远端安装路径：`/root/rapfi/`
- 使用二进制：`pbrain-rapfi-linux-clang-avx2`
- 权重文件：`mix9svqfreestyle_bsmix.bin.lz4`（自由规则）、
  `mix9svqrenju_bs15_*.bin.lz4`（连珠规则）、`mix9svqstandard_bs15.bin.lz4`（标准规则）
- 配置文件：`config.toml`（同目录自动加载）

## 远端机器

| 项目 | 值 |
|---|---|
| CPU | 255 核 Hygon C86-4G |
| 指令集 | avx2 / fma / bmi2（**无 avx512**，故选用 avx2 版） |
| 内存 | 750 GB |
| 加速卡 | 海光 DCU BW150 ×1（64 GB，仅供训练用） |
| 系统 | Ubuntu 22.04.5，Python 3.10 |

## 协议要点

采用 Piskvork Gomocup 协议，0 基坐标（`0..14`，越界如 `15,15` 报
`Coord is not valid or empty`）。

基本流程：

```
START 15
INFO thread_num 2
INFO timeout_turn 100
BOARD
x,y,color        # color: 1=黑 2=白，每行一手
...
DONE             # 引擎回复一手 "x,y"
```

候选分析（Yixin 扩展，参数换行传）：

```
YXNBEST
4
```

输出：

```
MESSAGE (1) -415 | 2-4 | I10 G8 F8
MESSAGE (2) -496 | 2-4 | I7 I10 H7
...
```

格式：`(名次) 评分 | 深度 | 最佳线`。最佳线为字母坐标（列字母 A-O + 行号 1-15）。

### ⚠️ YXNBEST 不能直接当蒸馏分布

实测发现三点：

1. `DONE` 之后引擎已把自己那手记入内部棋盘，此时再发 `YXNBEST` 分析的是**对手方**
2. 同一局面连续两次主搜索，最佳手可能不同（限时搜索，非确定性）：实测
   `(8,9)` 与 `(6,9)`
3. `YXNBEST` 给出的 top-4 候选**不包含**主搜索的最佳手，且搜索深度只有 2-4 层
   （README 明确说明 NBEST 会降低搜索深度）

**结论**：`YXNBEST` 是浅层多步分析，与主搜索结论不一致，不适合作为训练标签。
正式数据一律用**主搜索的一手做 one-hot policy**，`Eval` 做 value。
`analyze(top_k>0)` 仅保留为实验开关。

可用的调用顺序（若确需候选）：`BOARD…DONE`（读完走法）→ 再 `BOARD…DONE`
→ `YXNBEST n`。

## 实测性能（2 线程）

| timeout_turn | 单次搜索 | 吞吐（单进程） | 备注 |
|---|---|---|---|
| 50 | ~0 ms（秒回） | 822 pos/s | ❌ 未真正搜索，棋力弱，不可用 |
| 64 | ~0 ms（秒回） | 790 pos/s | ❌ 同上 |
| **100** | **~70 ms** | **19.4 moves/s** | ✅ 可用下限 |
| 300 | ~270 ms | ~3.5 moves/s | 更强，按需 |

自对弈实测：5 盘 × 60 手 = 300 手 / 15.5 s（timeout_turn=100，2 线程）。

容量估算：

- 64 常驻进程 × 19.4 ≈ **1200 手/秒**
- 10 万盘 × 60 手 = 600 万手 ≈ **80 分钟**
- 单进程内存占用约 13-45 MB，64 进程可忽略（750 GB 内存）

## 已知注意事项

1. **每条命令必须常驻进程内连续发送**，不能每个局面重启进程
   （启动 + 加载权重约数百毫秒，远大于一次搜索）
2. **timeout_turn 低于 100 会退化为不搜索**，必须 ≥100
3. **读取必须带超时**：`select` 对 Python 的 `TextIOWrapper` 不可靠
   （内部缓冲导致 select 看不到数据），应使用后台线程 + 队列读取
4. 若局面已终局，引擎可能不返回走法，需超时兜底
5. `YXNBEST` 是浅层分析、结论与主搜索不一致，**不用于训练标签**（见上节）
6. 限时搜索是**非确定性**的：同一局面多次搜索会给出不同但强度相近的走法。
   这对数据生成无害（相当于天然多样性），但不利于复现性实验
7. 引擎默认输出大量 `MESSAGE` 行，解析时需按前缀过滤

## 对项目的用途

- **Phase 1/2 数据源**：自对弈产生有棋型结构的真实棋局（替代随机走子）
- **蒸馏标签**：`YXNBEST` 的 top-N 候选评分 → policy 分布
- **评估基线**：调低 timeout_turn 作为对手

## 相关脚本（脚手架，位于远端）

- `tests/rapfi_probe.py`、`tests/rapfi_probe2.py`：协议探测
- `tests/rapfi_selfplay_probe.py`：自对弈吞吐测试
- `tests/rapfi_speed2.py`：不同 timeout_turn 的速度对比
- `tests/make_probe_input.py`：批量输入生成
