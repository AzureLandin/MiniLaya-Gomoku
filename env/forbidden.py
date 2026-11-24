"""向后兼容：禁手判定已迁至 game.forbidden（规则层）。"""
from game.forbidden import (  # noqa: F401
    count_fours,
    count_open_threes,
    forbidden_mask,
    is_forbidden,
    is_overline,
)
