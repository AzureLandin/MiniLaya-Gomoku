"""批量生成训练数据分片（.npz）：支持随机局面生成与 Rapfi 自对弈生成。"""
import argparse
import time
from pathlib import Path

import numpy as np

from data.dataset import save_shard
from data.generator import random_position
from data.teacher import DEFAULT_ENGINE, RapfiEngine
from game.rules import BOARD_SIZE


def generate_random_shards(total_positions, shard_size, out_dir, seed=0):
    """批量生成随机合法局面并分片保存。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    n_shards = (total_positions + shard_size - 1) // shard_size
    generated = 0
    start_time = time.time()

    for shard_idx in range(n_shards):
        count = min(shard_size, total_positions - shard_idx * shard_size)
        boards = np.empty((count, BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
        players = np.empty(count, dtype=np.int8)

        for i in range(count):
            board, player = random_position(rng=rng)
            boards[i] = board
            players[i] = player

        path = out / f"shard_{shard_idx:04d}.npz"
        np.savez_compressed(path, boards=boards, players=players)
        generated += count
        elapsed = time.time() - start_time
        print(f"[{shard_idx + 1}/{n_shards}] 保存 {path.name}: {count} 局面 ({generated}/{total_positions}, {elapsed:.1f}s)")


def _random_opening(rng, n_stones=3):
    """在棋盘中心 7×7 区域随机选取不重复的前几手开局，避免对局重复。"""
    center = BOARD_SIZE // 2
    opening = []
    used = set()
    while len(opening) < n_stones:
        row = center + int(rng.integers(-3, 4))
        col = center + int(rng.integers(-3, 4))
        if (row, col) not in used:
            used.add((row, col))
            opening.append((row, col))
    return opening


def generate_selfplay_shards(n_games, shard_size, out_dir,
                             engine_path=DEFAULT_ENGINE, cwd=None,
                             max_moves=80, timeout_turn=100, threads=2, seed=0):
    """驱动 Rapfi 自对弈并按 shard_size 切分保存训练分片。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    boards_buf = []
    policies_buf = []
    values_buf = []
    evals_buf = []
    shard_idx = 0
    total_saved = 0

    engine = RapfiEngine(
        engine_path=engine_path,
        cwd=cwd,
        timeout_turn=timeout_turn,
        threads=threads,
    )
    try:
        for game_idx in range(n_games):
            opening = _random_opening(rng, n_stones=3)
            game_data = engine.selfplay_game(max_moves=max_moves, opening=opening)
            if not game_data["boards"]:
                continue

            boards_buf.extend(game_data["boards"])
            policies_buf.extend(game_data["policies"])
            values_buf.extend(game_data["values"])
            evals_buf.extend(game_data["evals"])

            while len(boards_buf) >= shard_size:
                shard_path = out / f"shard_{shard_idx:04d}.npz"
                save_shard(
                    shard_path,
                    boards_buf[:shard_size],
                    policies_buf[:shard_size],
                    values_buf[:shard_size],
                    evals_buf[:shard_size],
                )
                boards_buf = boards_buf[shard_size:]
                policies_buf = policies_buf[shard_size:]
                values_buf = values_buf[shard_size:]
                evals_buf = evals_buf[shard_size:]
                shard_idx += 1
                total_saved += shard_size
                print(f"[分片 {shard_idx}] 已保存 {total_saved} 个局面 (当前对局 {game_idx + 1}/{n_games})")

        if boards_buf:
            shard_path = out / f"shard_{shard_idx:04d}.npz"
            save_shard(shard_path, boards_buf, policies_buf, values_buf, evals_buf)
            total_saved += len(boards_buf)
            print(f"[分片 {shard_idx + 1}] 已保存剩余 {len(boards_buf)} 个局面，共 {total_saved} 个")
    finally:
        engine.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="批量生成五子棋训练数据分片")
    parser.add_argument("--mode", choices=["random", "selfplay"], default="random")
    parser.add_argument("--n", type=int, default=500000, help="random 模式总局面数")
    parser.add_argument("--games", type=int, default=5000, help="selfplay 模式总对局数")
    parser.add_argument("--shard-size", type=int, default=None)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--engine", type=str, default=DEFAULT_ENGINE, help="Rapfi 引擎可执行文件路径")
    parser.add_argument("--cwd", type=str, default=None, help="Rapfi 引擎运行工作目录")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-moves", type=int, default=80)
    parser.add_argument("--timeout-turn", type=int, default=100)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    if args.mode == "random":
        generate_random_shards(
            total_positions=args.n,
            shard_size=args.shard_size or 50000,
            out_dir=args.out or "data/shards/random",
            seed=args.seed,
        )
    else:
        generate_selfplay_shards(
            n_games=args.games,
            shard_size=args.shard_size or 500,
            out_dir=args.out or "data/shards/selfplay",
            engine_path=args.engine,
            cwd=args.cwd,
            max_moves=args.max_moves,
            timeout_turn=args.timeout_turn,
            threads=args.threads,
            seed=args.seed,
        )
