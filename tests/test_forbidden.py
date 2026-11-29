"""禁手判定单测：长连、四四、三三，及五连优先、非禁手情形。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from game.constants import BOARD_SIZE, EMPTY, BLACK, WHITE
from game.forbidden import is_forbidden


def mkboard(moves):
    b = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
    for r, c, v in moves:
        b[r, c] = v
    return b


def test_overline():
    # 横向已有五连黑，延长到六 -> 长连禁手
    b = mkboard([(7, c, BLACK) for c in range(3, 8)])
    assert is_forbidden(b, 7, 8)


def test_five_wins_not_forbidden():
    # 补成恰好五连 -> 胜，不是禁手
    b = mkboard([(7, c, BLACK) for c in range(3, 7)])
    assert not is_forbidden(b, 7, 7)


def test_double_four():
    # 横: X X X . 在(7,6)补 -> 四五? 构造两条可成五的线
    # 横线 (7,3)(7,4)(7,5)(7,7) 落(7,6)成五；竖线 (5,6)(6,6)(8,6)(9,6) 落(7,6)成五
    b = mkboard([(7, 3, BLACK), (7, 4, BLACK), (7, 5, BLACK), (7, 7, BLACK),
                 (5, 6, BLACK), (6, 6, BLACK), (8, 6, BLACK), (9, 6, BLACK)])
    # (7,6) 落子本身直接成五（横线 3-7 + 竖线 5-9 都是五）→ 胜不判。
    # 换成不构成五的四四：横线只给三个子+一个远端子让它不能成五
    b2 = mkboard([(7, 3, BLACK), (7, 4, BLACK), (7, 5, BLACK), (7, 8, BLACK),
                  (5, 6, BLACK), (6, 6, BLACK), (8, 6, BLACK), (9, 6, BLACK),
                  (7, 9, BLACK)])
    # 竖线 5,6 / 6,6 / 8,6 / 9,6 落(7,6)成五 -> 还是胜。重新构造纯四四：
    # 竖线只有三子可成四: (5,6)(6,6)(8,6) + 落(7,6)成四(5-8)，再需远端补
    b3 = mkboard([(7, 3, BLACK), (7, 4, BLACK), (7, 5, BLACK),
                  (5, 6, BLACK), (6, 6, BLACK), (8, 6, BLACK), (9, 6, BLACK)])
    # 此时 (7,6): 竖线 5-9 落即成五 → 是五，测的是胜优先
    assert not is_forbidden(b3, 7, 6)
    # 真四四：落点成两个"四"，都不是五
    b4 = mkboard([(7, 3, BLACK), (7, 4, BLACK), (7, 5, BLACK),   # 横三
                  (5, 6, BLACK), (6, 6, BLACK), (8, 6, BLACK)])  # 竖三
    # (7,6) 落子：横向 3-6 四连，(7,7)可成五；竖向 5-8 四连，(4,6)/(9,6)可成五 → 四四
    assert is_forbidden(b4, 7, 6)


def test_double_three():
    # 活三三三：横 _XXX_ 竖 _XXX_ 交于 (7,6)
    b = mkboard([(7, 3, BLACK), (7, 4, BLACK), (7, 5, BLACK),
                 (5, 6, BLACK), (6, 6, BLACK)])
    # (7,6): 横 3-6 四连(活) , 竖 5-7 三连 + 还需? 竖向 (5,6)(6,6)(7,6) = 三，
    # (8,6) 落子成 5-8 四连活四 → 竖向是活三；横向落(7,6)后 3-6 是四不是三...
    # 修正：横向只给两子让(7,6)落成活三
    b2 = mkboard([(7, 4, BLACK), (7, 5, BLACK),
                  (5, 6, BLACK), (6, 6, BLACK)])
    # (7,6): 横 (4,5,6)三, 落(7,3)成 (3..6)活四? 端点(7,2)(7,7)空 → 活三
    #        竖 (5,6,7)三, 落(8,6)成 (5..8)四, 端点(4,6)(9,6)空 → 活三
    assert is_forbidden(b2, 7, 6)


def test_sleeping_three_not_forbidden():
    # 死三（无法走成活四的三）不算活三。
    # 横: X X X W 两端都被堵 -> 死三；竖: W X X X 上端堵且下端可成四但四的一端被堵 -> 死三
    b = mkboard([(7, 4, BLACK), (7, 5, BLACK), (7, 7, WHITE), (7, 2, WHITE),
                 (5, 6, BLACK), (6, 6, BLACK), (4, 6, WHITE), (9, 6, WHITE)])
    # 横向 (4,5)+落(7,6)=三，可补(7,7)成四但(7,7)是白、无法成五 → 死三
    # 竖向 (5,6)+落(7,6)=三，可补(8,6)成四，但四两端 (4,6)(9,6) 皆白 → 死三
    assert not is_forbidden(b, 7, 6)


def test_normal_move_not_forbidden():
    b = mkboard([(7, 7, BLACK), (8, 8, WHITE)])
    assert not is_forbidden(b, 9, 9)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name} ok")
