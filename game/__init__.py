"""规则层：棋盘常量、胜负/合法性判定、局面与对局流程。

本包不依赖 torch、HTTP 或任何前端；模型与界面都只能通过这里的公开 API
（game.rules / game.state.GameState / game.game.Game）与棋局交互。
"""
