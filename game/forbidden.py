"""五子棋禁手判定（仅黑方）：三三禁手、四四禁手、长连禁手。

属于规则层，独立于棋盘/对局/前端；公开入口统一从 game.rules 取。

规则约定：
  - 黑方下出恰好五连 -> 胜（优先于一切禁手判定，不算禁手）
  - 黑方形成六连及以上 -> 长连禁手
  - 黑方一手同时形成两个及以上"四" -> 四四禁手
  - 黑方一手同时形成两个及以上"活三" -> 三三禁手
  - 白方无禁手（长连算胜）

判定方式：不用棋型模板，统一用"模拟落子"的几何判定——
  - "四"：该方向上存在空点 q，落黑子后恰好成五连
  - "活三"：该方向上存在空点 q，落黑子后形成恰好4连块，
           且该4块至少一端 e 落子能恰好成五（e 自身非禁手点）
"""
import numpy as np

from game.constants import BOARD_SIZE, EMPTY, BLACK, WHITE

DIRS = [(0, 1), (1, 0), (1, 1), (1, -1)]   # 横 竖 主斜 副斜


def _in(r, c):
    return 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE


def _run_through(board, r, c, dr, dc, color):
    """过 (r,c) 在 (dr,dc) 方向上的同色连续子数（含自身）。board[r,c] 应为 color。"""
    n = 1
    for sign in (1, -1):
        i, j = r + dr * sign, c + dc * sign
        while _in(i, j) and board[i, j] == color:
            n += 1
            i += dr * sign
            j += dc * sign
    return n


def _block_through(board, r, c, dr, dc, color):
    """返回过 (r,c) 的同色连续块的 [起点, 终点) 两端坐标 (在外侧第一个非color格)。"""
    rs, cs = r, c
    i, j = r - dr, c - dc
    while _in(i, j) and board[i, j] == color:
        rs, cs = i, j
        i -= dr
        j -= dc
    # (i,j) 是负端外第一格
    neg_end = (i, j)
    i, j = r + dr, c + dc
    while _in(i, j) and board[i, j] == color:
        i += dr
        j += dc
    pos_end = (i, j)   # 正端外第一格
    return neg_end, pos_end


def _empty_near(board, r, c, dr, dc, dist=4):
    """沿方向线返回 (r,c) 两侧 dist 格范围内的空点。"""
    pts = []
    for sign in (1, -1):
        for k in range(1, dist + 1):
            i, j = r + dr * sign * k, c + dc * sign * k
            if not _in(i, j):
                break
            if board[i, j] == EMPTY:
                pts.append((i, j))
    return pts


def _is_overline(board, r, c):
    """board[r,c]=黑 时，是否存在 ≥6 连。"""
    return any(_run_through(board, r, c, dr, dc, BLACK) >= 6 for dr, dc in DIRS)


def _forms_five(board, r, c):
    """假设在空点 (r,c) 落黑子，能否形成恰好五连（不含长连）。"""
    if board[r, c] != EMPTY:
        return False
    board[r, c] = BLACK
    ok = any(_run_through(board, r, c, dr, dc, BLACK) == 5 for dr, dc in DIRS)
    board[r, c] = EMPTY
    return ok


def _simple_illegal(board, r, c):
    """浅层禁手检查：只看长连和四四（忽略三三嵌套，防无限递归）。"""
    board[r, c] = BLACK
    if _is_overline(board, r, c):
        board[r, c] = EMPTY
        return True
    fours = _four_dirs(board, r, c, check_overline=False)
    board[r, c] = EMPTY
    return fours >= 2


def _four_dirs(board, r, c, check_overline=True):
    """假设黑已在 (r,c)，返回形成"四"的方向数。

    定义：该方向线上存在空点 q（含端点），黑落 q 后恰好成五连。
    check_overline=True 时先排除 (r,c) 自身已是长连的情况（此时整体已是长连禁手，
    不再按四四计）。
    """
    if check_overline and _is_overline(board, r, c):
        return 0
    cnt = 0
    for dr, dc in DIRS:
        found = False
        # 枚举该线上可能"补成五"的空点（五连跨度最多5，含p，故搜 ±4 足够）
        for q in _empty_near(board, r, c, dr, dc, dist=4):
            board[q[0], q[1]] = BLACK
            if _run_through(board, q[0], q[1], dr, dc, BLACK) == 5:
                found = True
            board[q[0], q[1]] = EMPTY
            if found:
                break
        if found:
            cnt += 1
    return cnt


def _live_three_dirs(board, r, c):
    """假设黑已在 (r,c)，返回形成"活三"的方向数。

    活三 = 该方向存在空点 q，使落子后形成恰好4连块，且该4块
    至少一端 e 落子能恰好成五、且 e 不是黑方禁手点（浅层判定）。
    """
    cnt = 0
    for dr, dc in DIRS:
        live = False
        for q in _empty_near(board, r, c, dr, dc, dist=4):
            board[q[0], q[1]] = BLACK
            if _run_through(board, q[0], q[1], dr, dc, BLACK) == 4:
                neg_end, pos_end = _block_through(board, q[0], q[1], dr, dc, BLACK)
                for e in (neg_end, pos_end):
                    if not _in(*e) or board[e[0], e[1]] != EMPTY:
                        continue
                    if _forms_five(board, *e) and not _simple_illegal(board, *e):
                        live = True
                        break
            board[q[0], q[1]] = EMPTY
            if live:
                break
        if live:
            cnt += 1
    return cnt


def is_forbidden(board, row, col):
    """黑方在 (row,col) 落子是否禁手。board 为 np.ndarray，(row,col) 必须为空。"""
    if board[row, col] != EMPTY:
        return False

    board[row, col] = BLACK
    try:
        # 五连优先：恰好五 = 胜，非禁手
        runs = [_run_through(board, row, col, dr, dc, BLACK) for dr, dc in DIRS]
        if any(n == 5 for n in runs):
            return False
        if any(n >= 6 for n in runs):
            return True                       # 长连禁手
        if _four_dirs(board, row, col, check_overline=False) >= 2:
            return True                       # 四四禁手
        if _live_three_dirs(board, row, col) >= 2:
            return True                       # 三三禁手
        return False
    finally:
        board[row, col] = EMPTY


def forbidden_mask(board, current_player):
    """返回 225 维 bool：True=该空点是禁手点（仅黑方有）。"""
    mask = np.zeros(BOARD_SIZE * BOARD_SIZE, dtype=bool)
    if current_player != BLACK:
        return mask
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if board[r, c] == EMPTY and is_forbidden(board, r, c):
                mask[r * BOARD_SIZE + c] = True
    return mask


# 兼容旧签名（供调试）
def count_open_threes(board, row, col):
    board[row, col] = BLACK
    n = _live_three_dirs(board, row, col)
    board[row, col] = EMPTY
    return n


def count_fours(board, row, col):
    board[row, col] = BLACK
    n = _four_dirs(board, row, col, check_overline=False)
    board[row, col] = EMPTY
    return n


def is_overline(board, row, col):
    board[row, col] = BLACK
    n = _is_overline(board, row, col)
    board[row, col] = EMPTY
    return n
