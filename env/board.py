"""向后兼容层：棋局引擎已迁至 `game/`。

新代码请直接用：
  - 规则        `game.rules`
  - 局面值对象  `game.state.GameState`
  - 对局门面    `game.game.Game`

本模块保留旧的导入路径（BOARD_SIZE / EMPTY / BLACK / WHITE / GomokuBoard），
迁移完成后可删除。
"""
from game.constants import BOARD_SIZE, EMPTY, BLACK, WHITE  # noqa: F401
from game.game import Game
from game.rules import check_win


class GomokuBoard(Game):
    """旧名字，等价于 `game.Game`。仅作兼容，不要在新代码里用。"""

    def _check_win(self, row, col):
        """兼容旧的私有方法。"""
        return check_win(self.board, row, col)
