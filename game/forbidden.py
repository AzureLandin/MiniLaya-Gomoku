"""黑方禁手判定：长连禁手、四四禁手、三三禁手。

规则约定：
  1. 黑方恰好五连 -> 直接判胜，优先级高于所有禁手。
  2. 黑方形成六连及以上 -> 长连禁手。
  3. 黑方一手同时形成两个及以上「四」 -> 四四禁手。
  4. 黑方一手同时形成两个及以上「活三」 -> 三三禁手。
  5. 白方无禁手（长连也算胜）。
"""
import numpy as np

from game.rules import BOARD_SIZE, EMPTY, BLACK, DIRS, in_bounds


def _place(board, row, col, color=BLACK):
    """返回在 (row, col) 模拟落子后的新棋盘拷贝，不修改原棋盘。"""
    new_board = board.copy()
    new_board[row, col] = color
    return new_board


def _count_line(board, row, col, dr, dc, color):
    """统计经过 (row, col) 在 (dr, dc) 方向上的连续同色棋子数（含自身）。"""
    count = 1
    for sign in (1, -1):
        r = row + dr * sign
        c = col + dc * sign
        while in_bounds(r, c) and board[r, c] == color:
            count += 1
            r += dr * sign
            c += dc * sign
    return count


def _line_ends(board, row, col, dr, dc, color):
    """返回过 (row, col) 的连续同色棋块两端外侧的第一格坐标 (neg_end, pos_end)。"""
    r = row - dr
    c = col - dc
    while in_bounds(r, c) and board[r, c] == color:
        r -= dr
        c -= dc
    neg_end = (r, c)

    r = row + dr
    c = col + dc
    while in_bounds(r, c) and board[r, c] == color:
        r += dr
        c += dc
    pos_end = (r, c)
    return neg_end, pos_end


def _empty_neighbors(board, row, col, dr, dc, dist=4):
    """收集沿方向线在 (row, col) 两侧 dist 格范围内的空点。"""
    points = []
    for sign in (1, -1):
        for step in range(1, dist + 1):
            r = row + dr * sign * step
            c = col + dc * sign * step
            if not in_bounds(r, c):
                break
            if board[r, c] == EMPTY:
                points.append((r, c))
    return points


def _is_overline(board, row, col):
    """判断黑子在 (row, col) 处是否形成六连及以上。"""
    for dr, dc in DIRS:
        if _count_line(board, row, col, dr, dc, BLACK) >= 6:
            return True
    return False


def _can_form_exact_five(board, row, col):
    """判断空点 (row, col) 落黑子后，是否能形成恰好五连。"""
    if board[row, col] != EMPTY:
        return False
    placed = _place(board, row, col, BLACK)
    for dr, dc in DIRS:
        if _count_line(placed, row, col, dr, dc, BLACK) == 5:
            return True
    return False


def _count_fours(board, row, col):
    """统计黑子已在 (row, col) 时，能通过再补一子恰好成五的「四」方向数。"""
    count = 0
    for dr, dc in DIRS:
        for qr, qc in _empty_neighbors(board, row, col, dr, dc, dist=4):
            after_q = _place(board, qr, qc, BLACK)
            if _count_line(after_q, qr, qc, dr, dc, BLACK) == 5:
                count += 1
                break
    return count


def _is_simple_forbidden(board, row, col):
    """浅层禁手检查：只看长连与四四（防止活三判定时递归死循环）。"""
    placed = _place(board, row, col, BLACK)
    if _is_overline(placed, row, col):
        return True
    return _count_fours(placed, row, col) >= 2


def _count_live_threes(board, row, col):
    """统计黑子已在 (row, col) 时，能形成「活三」的方向数。

    活三：沿该方向存在空点 q，落黑子后成恰好 4 连块，且该 4 连块至少有一端
    落子可以恰好成五，同时该端点自身不是浅层禁手点。
    """
    count = 0
    for dr, dc in DIRS:
        found_live = False
        for qr, qc in _empty_neighbors(board, row, col, dr, dc, dist=4):
            after_q = _place(board, qr, qc, BLACK)
            if _count_line(after_q, qr, qc, dr, dc, BLACK) != 4:
                continue
            neg_end, pos_end = _line_ends(after_q, qr, qc, dr, dc, BLACK)
            for end_r, end_c in (neg_end, pos_end):
                if not in_bounds(end_r, end_c) or after_q[end_r, end_c] != EMPTY:
                    continue
                if _can_form_exact_five(after_q, end_r, end_c) and not _is_simple_forbidden(after_q, end_r, end_c):
                    found_live = True
                    break
            if found_live:
                break
        if found_live:
            count += 1
    return count


def is_forbidden(board, row, col):
    """判断黑方在空点 (row, col) 落子是否触犯禁手。"""
    if board[row, col] != EMPTY:
        return False

    placed = _place(board, row, col, BLACK)
    has_five = False
    has_overline = False
    for dr, dc in DIRS:
        run_len = _count_line(placed, row, col, dr, dc, BLACK)
        if run_len == 5:
            has_five = True
        elif run_len >= 6:
            has_overline = True

    # 恰好五连优先判定为胜，不算禁手
    if has_five:
        return False
    if has_overline:
        return True
    if _count_fours(placed, row, col) >= 2:
        return True
    if _count_live_threes(placed, row, col) >= 2:
        return True
    return False


def forbidden_mask(board, current_player):
    """返回 225 维布尔掩码：True 表示该空点是黑方禁手点。"""
    mask = np.zeros(BOARD_SIZE * BOARD_SIZE, dtype=bool)
    if current_player != BLACK:
        return mask
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            if board[row, col] == EMPTY and is_forbidden(board, row, col):
                mask[row * BOARD_SIZE + col] = True
    return mask
