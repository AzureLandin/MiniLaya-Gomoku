"""五子棋基础规则：棋盘常量、边界检查、对手切换与五连判定。"""

BOARD_SIZE = 15

EMPTY = 0
BLACK = 1
WHITE = 2

# 横向、纵向、主对角线、副对角线四个方向
DIRS = ((0, 1), (1, 0), (1, 1), (1, -1))


def in_bounds(row, col):
    return 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE


def opponent(player):
    if player == BLACK:
        return WHITE
    return BLACK


def check_win(board, row, col):
    """判断 (row, col) 落子后是否在任意方向连成五子及以上。"""
    if not in_bounds(row, col) or board[row, col] == EMPTY:
        return False

    color = int(board[row, col])
    # 沿四个方向分别向正反两侧统计连续同色子
    for dr, dc in DIRS:
        count = 1
        for sign in (1, -1):
            r = row + dr * sign
            c = col + dc * sign
            while in_bounds(r, c) and board[r, c] == color:
                count += 1
                r += dr * sign
                c += dc * sign
        if count >= 5:
            return True
    return False
