"""批量预生成局面对 npz 分片。

两种数据源：
1. 随机走子局面（`pregen`）：快，但无棋型结构（见 docs/ISSUES.md ISSUE-002）
2. Rapfi 自对弈（`pregen_selfplay`）：有真实棋型，且直接带 policy/value 标签，
   Phase 1 与 Phase 2 共用同一批分片

用法：
  python -m data.pregen --n 500000 --shard-size 50000 --out data/shards/random --workers 8
  python -m data.pregen --mode selfplay --games 5000 --shard-size 500 \
      --out data/shards/selfplay --workers 32
"""
import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from data.generator import random_position

DEFAULT_ENGINE = "/root/rapfi/pbrain-rapfi-linux-clang-avx2"
DEFAULT_CWD = "/root/rapfi"


def _gen_chunk(args):
    """每个进程生成 count 个局面，返回堆叠数组。"""
    count, seed = args
    rng = np.random.default_rng(seed)
    boards = np.empty((count, 15, 15), dtype=np.int8)
    players = np.empty(count, dtype=np.int8)
    n_moves = np.empty(count, dtype=np.int16)
    for i in range(count):
        b, p = random_position(rng=rng)
        boards[i] = b
        players[i] = p
        n_moves[i] = (b != 0).sum()
    return boards, players, n_moves


def pregen(n, shard_size, out_dir, workers=8, seed=0):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    n_shards = (n + shard_size - 1) // shard_size
    t0 = time.time()
    total = 0
    with Pool(workers) as pool:
        for s in range(n_shards):
            count = min(shard_size, n - s * shard_size)
            # 一个 shard 拆成 workers 份并行
            chunks = [(count // workers + (1 if i < count % workers else 0),
                       seed + s * workers + i) for i in range(workers)]
            parts = pool.map(_gen_chunk, chunks)
            boards = np.concatenate([p[0] for p in parts])[:count]
            players = np.concatenate([p[1] for p in parts])[:count]
            n_moves = np.concatenate([p[2] for p in parts])[:count]
            path = out / f"shard_{s:04d}.npz"
            np.savez_compressed(path, boards=boards, players=players, n_moves=n_moves)
            total += count
            dt = time.time() - t0
            print(f"[{s+1}/{n_shards}] {path.name}: {count} boards "
                  f"({total}/{n}, {dt:.0f}s, {total/dt:.0f}/s)", flush=True)
    print(f"done: {total} boards -> {out}")


# ---------------- Rapfi 自对弈产局 ----------------

_WORKER_TEACHER = None


def _restart_worker_teacher():
    """引擎崩溃后重建常驻进程。"""
    global _WORKER_TEACHER
    try:
        if _WORKER_TEACHER is not None:
            _WORKER_TEACHER.engine.p.kill()
    except Exception:
        pass
    from data.teacher import RapfiTeacher
    _WORKER_TEACHER = RapfiTeacher(
        _WORKER_CFG["engine_path"], _WORKER_CFG["cwd"],
        _WORKER_CFG["timeout_turn"], _WORKER_CFG["threads"],
        depth=_WORKER_CFG.get("depth"), max_nodes=_WORKER_CFG.get("max_nodes"),
        search_timeout=_WORKER_CFG["search_timeout"])


def _teacher_alive():
    return (_WORKER_TEACHER is not None
            and _WORKER_TEACHER.engine.p.poll() is None)


_WORKER_CFG = {}


def _init_worker(engine_path, cwd, timeout_turn, threads, depth=None,
                 max_nodes=None, search_timeout=10.0):
    global _WORKER_CFG
    _WORKER_CFG = dict(engine_path=engine_path, cwd=cwd,
                       timeout_turn=timeout_turn, threads=threads,
                       depth=depth, max_nodes=max_nodes,
                       search_timeout=search_timeout)
    _restart_worker_teacher()


def win_points(board, color):
    """225 维 bool：该空点落子后是否立即成五（规则标签，供辅助头用）。

    纯规则计算，不需要引擎；成本远小于一次引擎搜索。
    """
    from env.board import BOARD_SIZE
    out = np.zeros(BOARD_SIZE * BOARD_SIZE, dtype=bool)
    dirs = ((0, 1), (1, 0), (1, 1), (1, -1))
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if board[r, c] != 0:
                continue
            for dr, dc in dirs:
                n = 1
                for sign in (1, -1):
                    rr, cc = r + dr * sign, c + dc * sign
                    while (0 <= rr < BOARD_SIZE and 0 <= cc < BOARD_SIZE
                           and board[rr, cc] == color):
                        n += 1
                        rr += dr * sign
                        cc += dc * sign
                if n >= 5:
                    out[r * BOARD_SIZE + c] = True
                    break
    return out


def _gen_games(args):
    """worker：自对弈 n_games 盘，返回 (boards, policies, values, evals, win_masks)。

    单盘失败（引擎崩溃/超时）自动重建引擎并跳过，不影响整体任务。
    """
    n_games, seed, max_moves = args
    rng = np.random.default_rng(seed)
    B, P, V, E, W, D, T, S, I = [], [], [], [], [], [], [], [], []
    fails = truncated = completed = 0
    incomplete_reasons = {}
    last_error = None
    for game_index in range(n_games):
        if not _teacher_alive():
            _restart_worker_teacher()
        # 开局随机化：前 3 手在中心 7x7 内随机（确定性老师下，仅随机 1 手会导致
        # 同一开局反复产出完全相同的对局，实测 34 万局面只有 870 个唯一盘面）
        opening, used = [], set()
        while len(opening) < 3:
            r = 7 + int(rng.integers(-3, 4))
            c = 7 + int(rng.integers(-3, 4))
            if (r, c) in used:
                continue
            used.add((r, c))
            opening.append((r, c))
        try:
            g = _WORKER_TEACHER.selfplay_game(max_moves=max_moves,
                                              opening=opening)
        except Exception as exc:
            fails += 1
            last_error = f"{type(exc).__name__}: {exc}"
            _restart_worker_teacher()
            continue
        # 80 手截断或非法退出不是平局；深度实验不把其 value 记为 0。
        if (not g["boards"] or
                (_WORKER_CFG.get("depth") is not None and g["winner"] == 0)):
            truncated += 1
            reason = g.get("termination", "unknown")
            incomplete_reasons[reason] = incomplete_reasons.get(reason, 0) + 1
            continue
        completed += 1
        B.append(np.stack(g["boards"]))
        P.append(np.stack(g["policies"]))
        V.append(np.asarray(g["values"], dtype=np.float32))
        E.append(np.asarray(g["evals"], dtype=np.float32))
        W.append(np.stack([win_points(b, col)
                           for b, col in zip(g["boards"], g["colors"])]))
        D.append(np.asarray(g["reported_depths"], dtype=np.int16))
        T.append(np.asarray(g["search_seconds"], dtype=np.float32))
        S.append(np.full(len(g["boards"]), seed, dtype=np.int64))
        I.append(np.full(len(g["boards"]), game_index, dtype=np.int16))
    if fails or truncated:
        print(f"[worker seed={seed}] failed={fails} incomplete={truncated}"
              f" reasons={incomplete_reasons} last_error={last_error}", flush=True)
    stats = dict(attempted=n_games, completed=completed, failed=fails,
                 incomplete=truncated)
    if not B:
        return None, stats
    return ((np.concatenate(B), np.concatenate(P), np.concatenate(V),
             np.concatenate(E), np.concatenate(W), np.concatenate(D),
             np.concatenate(T), np.concatenate(S), np.concatenate(I)), stats)


def pregen_selfplay(n_games, shard_size, out_dir, workers=16, max_moves=80,
                    engine_path=DEFAULT_ENGINE, cwd=DEFAULT_CWD,
                    timeout_turn=100, threads=2, seed=0, depth=None,
                    max_nodes=None, search_timeout=10.0):
    """并行自对弈产局，按分片写 npz（boards/policies/values/sources）。"""
    if depth is not None and max_nodes is not None:
        raise ValueError("深度实验不能同时设置节点上限")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if depth is not None:
        if any(out.glob("shard_*.npz")):
            raise FileExistsError(f"输出目录已有分片，拒绝覆盖：{out}")
        from data.teacher import prepare_depth_config
        prepare_depth_config(cwd, depth)  # 在启动 worker 之前校验，避免反复重启
    n_games = int(n_games)
    print(f"config: games={n_games} depth_limit={depth} max_nodes={max_nodes} "
          f"seed={seed} workers={workers} max_moves={max_moves} "
          f"search_timeout={search_timeout}s output={out}", flush=True)
    # 细粒度任务：每块 50 盘，边跑边落盘（整块返回会导致长时间无输出）
    chunk = max(1, min(50, n_games // workers))

    t0 = time.time()
    total_boards = 0
    shard_idx = 0
    totals = dict(attempted=0, completed=0, failed=0, incomplete=0)
    buf = {k: [] for k in ("boards", "policies", "values", "evals", "win_masks",
                           "reported_depths", "search_seconds", "opening_seed",
                           "opening_index")}

    def write_shard(n_take):
        nonlocal shard_idx, total_boards, buf
        cat = {k: np.concatenate(v) for k, v in buf.items()}
        take = {k: v[:n_take] for k, v in cat.items()}
        rest = {k: v[n_take:] for k, v in cat.items()}
        path = out / f"shard_{shard_idx:04d}.npz"
        payload = dict(
            boards=take["boards"].astype(np.int8),
            policies=take["policies"].astype(np.float32),
            values=take["values"].astype(np.float32),
            evals=take["evals"].astype(np.float32),
            win_masks=take["win_masks"].astype(np.bool_),
            sources=np.full(n_take, 1, dtype=np.int64),
        )
        if depth is not None:
            payload["teacher_depth_limit"] = np.full(n_take, depth, dtype=np.int16)
            payload["reported_depth"] = take["reported_depths"].astype(np.int16)
            payload["search_seconds"] = take["search_seconds"].astype(np.float32)
            payload["opening_seed"] = take["opening_seed"].astype(np.int64)
            payload["opening_index"] = take["opening_index"].astype(np.int16)
        np.savez_compressed(path, **payload)
        total_boards += n_take
        print(f"[shard {shard_idx}] {n_take} positions "
              f"({total_boards} total, {time.time()-t0:.0f}s)", flush=True)
        shard_idx += 1
        buf = {k: ([v] if len(v) else []) for k, v in rest.items()}

    n_tasks = (n_games + chunk - 1) // chunk
    tasks = [(min(chunk, n_games - i * chunk), seed + 1000 * i, max_moves)
             for i in range(n_tasks)]
    with Pool(workers, initializer=_init_worker,
              initargs=(engine_path, cwd, timeout_turn, threads, depth,
                        max_nodes, search_timeout)) as pool:
        for res, stats in pool.imap_unordered(_gen_games, tasks):
            for key in totals:
                totals[key] += stats[key]
            if depth is not None:
                print(f"[progress] attempted={totals['attempted']}/{n_games} "
                      f"completed={totals['completed']} failed={totals['failed']} "
                      f"incomplete={totals['incomplete']}", flush=True)
            if res is None:
                continue
            b, p, v, e, w, d, t, s, i = res
            buf["boards"].append(b); buf["policies"].append(p)
            buf["values"].append(v); buf["evals"].append(e)
            buf["win_masks"].append(w)
            buf["reported_depths"].append(d); buf["search_seconds"].append(t)
            buf["opening_seed"].append(s); buf["opening_index"].append(i)
            total_buffered = sum(len(x) for x in buf["boards"])
            while total_buffered >= shard_size:
                write_shard(shard_size)
                total_buffered = sum(len(x) for x in buf["boards"])
    remaining = sum(len(x) for x in buf["boards"])
    if remaining:
        write_shard(remaining)
    print(f"done: attempted={totals['attempted']} completed={totals['completed']} "
          f"failed={totals['failed']} incomplete={totals['incomplete']} "
          f"-> {total_boards} positions in {out} ({time.time()-t0:.0f}s)")


def structure_stats(shard_dir):
    """结构统计：已落子格子的相邻已落子格中同色比例（随机走子约 0.5）。"""
    from env.board import BOARD_SIZE
    boards = np.concatenate([np.load(p)["boards"] for p in sorted(Path(shard_dir).glob("*.npz"))])
    same = tot = 0
    for b in boards:
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                v = b[r, c]
                if v == 0:
                    continue
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        rr, cc = r + dr, c + dc
                        if 0 <= rr < BOARD_SIZE and 0 <= cc < BOARD_SIZE and b[rr, cc] != 0:
                            tot += 1
                            same += int(b[rr, cc] == v)
    return same / max(tot, 1), len(boards)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["random", "selfplay", "stats"], default="random")
    ap.add_argument("--n", type=int, default=500000)
    ap.add_argument("--games", type=int, default=5000)
    ap.add_argument("--shard-size", type=int, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-moves", type=int, default=80)
    ap.add_argument("--timeout-turn", type=int, default=100)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--depth", type=int, default=None,
                    help="搜索深度上限（复杂局面可能很慢）")
    ap.add_argument("--nodes", type=int, default=None,
                    help="固定搜索节点数（推荐的确定性老师模式，ISSUE-006）")
    ap.add_argument("--search-timeout", type=float, default=10.0,
                    help="客户端每次等待搜索的秒数；深度模式超时丢弃该局")
    a = ap.parse_args()

    if a.mode == "random":
        pregen(a.n, a.shard_size or 50000, a.out or "data/shards/random",
               a.workers, a.seed)
    elif a.mode == "selfplay":
        pregen_selfplay(a.games, a.shard_size or 500,
                        a.out or "data/shards/selfplay", a.workers,
                        a.max_moves, timeout_turn=a.timeout_turn,
                        threads=a.threads, seed=a.seed, depth=a.depth,
                        max_nodes=a.nodes, search_timeout=a.search_timeout)
    else:
        ratio, n = structure_stats(a.out or "data/shards/selfplay")
        print(f"same-color neighbor ratio: {ratio:.3f} over {n} positions")
