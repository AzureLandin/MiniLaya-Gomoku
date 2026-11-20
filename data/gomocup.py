"""Gomocup 公开棋谱解析。

常见格式：.psq (Piskvork) —— 每行 "x,y" 一手，或带头部信息；
解析后还原局面序列 + 终局胜负，产出 BC 数据。

TODO: 确定具体数据源后补全解析逻辑。
"""


def parse_psq(path):
    """解析 .psq 棋谱 -> [(board_history, winner), ...]"""
    raise NotImplementedError


def psq_to_samples(path):
    """棋谱 -> [(board, move_idx, winner), ...]，供 dataset.py 转 one-hot + value 标签。"""
    raise NotImplementedError
