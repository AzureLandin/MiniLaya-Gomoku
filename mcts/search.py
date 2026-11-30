"""推理端 MCTS（PUCT 算法）：用模型策略作先验概率，用模型估值评估叶节点。"""
import numpy as np
import torch

from game.game import Game
from game.rules import BOARD_SIZE, EMPTY
from model.transform import encode_game

N_CELLS = BOARD_SIZE * BOARD_SIZE


class MCTSNode:
    """蒙特卡洛搜索树节点，直接持有当前局面 Game 拷贝。"""

    def __init__(self, game: Game, prior=1.0, terminal=False, terminal_value=0.0):
        self.prior = prior
        self.visits = 0
        self.value_sum = 0.0
        self.game = game
        self.priors = None
        self.legal_idx = None
        self.children = {}
        self.terminal = terminal
        self.terminal_value = terminal_value
        self.expanded = False

    def q_value(self):
        """当前节点的平均价值（从本节点行棋方视角计算）。"""
        if self.visits == 0:
            return 0.0
        return self.value_sum / self.visits

    def child(self, action):
        """按需惰性创建并返回落子动作对应的子节点。"""
        if action in self.children:
            return self.children[action]

        row = action // BOARD_SIZE
        col = action % BOARD_SIZE
        next_game = self.game.copy()
        prior = self.priors[action]

        if next_game.play(row, col):
            has_winner = next_game.winner != EMPTY
            is_terminal = next_game.is_over()
            # 对上一手而言获胜，因此站在子节点（下一手行棋方）视角价值为 -1.0
            terminal_value = -1.0 if has_winner else 0.0
            node = MCTSNode(
                next_game,
                prior=prior,
                terminal=is_terminal,
                terminal_value=terminal_value,
            )
        else:
            node = MCTSNode(self.game.copy(), prior=prior, terminal=True, terminal_value=0.0)

        self.children[action] = node
        return node


class MCTS:
    """PUCT 蒙特卡洛树搜索。"""

    def __init__(self, model, device, c_puct=1.5, n_simulations=200):
        self.model = model
        self.device = device
        self.c_puct = c_puct
        self.n_simulations = n_simulations

    def _evaluate(self, node, legal_mask):
        """调用神经网络评估当前节点，返回 (合法位置先验分布, 局面估值)。"""
        board, legal = encode_game(node.game, legal_mask)
        board = board.to(self.device)
        legal = legal.to(self.device)
        with torch.no_grad():
            logits, value, _ = self.model(board, legal_mask=legal)
        priors = torch.softmax(logits, dim=-1)[0].cpu().numpy().astype(np.float64)
        return priors, float(value.item())

    def _expand_and_evaluate(self, node):
        """第 2 & 3 步（展开与评估）：记录合法动作先验概率并返回叶子估值。"""
        legal_mask = node.game.legal_mask()
        priors, value = self._evaluate(node, legal_mask)
        legal_idx = np.nonzero(legal_mask)[0]

        if len(legal_idx) == 0:
            node.terminal = True
            node.terminal_value = 0.0
            node.expanded = True
            return 0.0

        total_prior = priors[legal_idx].sum()
        if total_prior > 0:
            priors[legal_idx] = priors[legal_idx] / total_prior
        else:
            priors[legal_idx] = 1.0 / len(legal_idx)

        node.priors = priors
        node.legal_idx = legal_idx
        node.expanded = True
        return value

    def _select(self, node):
        """第 1 步（选择）：按 PUCT 公式挑选得分最高的动作。"""
        sqrt_parent_visits = max(node.visits, 1) ** 0.5
        best_action = -1
        best_score = -1e18

        for idx in node.legal_idx:
            action = int(idx)
            child = node.children.get(action)
            if child is None or child.visits == 0:
                q_from_parent = 0.0
                child_visits = 0
            else:
                # 子节点估值站在对手视角，取反后才是当前节点视角
                q_from_parent = -child.q_value()
                child_visits = child.visits

            exploration = self.c_puct * node.priors[action] * sqrt_parent_visits / (1 + child_visits)
            score = q_from_parent + exploration
            if score > best_score:
                best_score = score
                best_action = action
        return best_action

    def _backpropagate(self, path, value):
        """第 4 步（回传）：沿搜索路径自底向上交替取反更新访问数与累计价值。"""
        for node in reversed(path):
            node.visits += 1
            node.value_sum += value
            value = -value

    def search(self, game: Game, temperature=0.0):
        """从当前局面出发执行 n_simulations 次模拟，返回 225 维动作概率分布。"""
        if game.is_over():
            return np.zeros(N_CELLS, dtype=np.float32)

        root = MCTSNode(game.copy())
        self._expand_and_evaluate(root)
        if root.terminal or root.legal_idx is None:
            return np.zeros(N_CELLS, dtype=np.float32)

        for _ in range(self.n_simulations):
            node = root
            path = [node]

            # 1. 选择：沿着已展开节点向下走到叶节点
            while node.expanded and not node.terminal:
                action = self._select(node)
                if action < 0:
                    break
                node = node.child(action)
                path.append(node)
                if not node.expanded and not node.terminal:
                    break

            # 2 & 3. 展开与评估
            if node.terminal:
                value = node.terminal_value
            else:
                value = self._expand_and_evaluate(node)

            # 4. 回传
            self._backpropagate(path, value)

        visits = np.zeros(N_CELLS, dtype=np.float64)
        for action, child in root.children.items():
            visits[action] = child.visits

        if visits.sum() == 0:
            return np.asarray(root.priors, dtype=np.float32)

        if temperature <= 0:
            probs = np.zeros(N_CELLS, dtype=np.float32)
            probs[int(visits.argmax())] = 1.0
            return probs

        scaled = visits ** (1.0 / temperature)
        return (scaled / scaled.sum()).astype(np.float32)

    def best_move(self, game: Game, temperature=0.0):
        """搜索并返回最优落子坐标 (row, col)；无合法动作时返回 None。"""
        if game.is_over():
            return None
        probs = self.search(game, temperature=temperature)
        if probs.sum() == 0:
            return None
        best_action = int(probs.argmax())
        row = best_action // BOARD_SIZE
        col = best_action % BOARD_SIZE
        return (row, col)
