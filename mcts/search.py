"""推理端 MCTS：模型 policy 当先验（PUCT），value 当叶子评估。

只用于推理增强，不参与训练（区别于 AlphaZero 训练端 MCTS）。
规则由 game/ 提供：节点直接持有 GameState，树内也走正式规则（含禁手），
不再自带第二套棋盘与胜负判定。

效率设计：子节点惰性创建——展开时只记录先验和合法动作，
被选中时才真正建节点，避免每次展开都建 225 个子节点。

用法：
    mcts = MCTS(model, device, n_simulations=200)
    probs = mcts.search(game.state)      # 225 维访问次数分布
    move = mcts.best_move(game.state)
"""
import numpy as np
import torch

from game.constants import BOARD_SIZE, EMPTY
from game.state import GameState
from model.transform import encode

N_CELLS = BOARD_SIZE * BOARD_SIZE


class MCTSNode:
    """局面节点，持有 GameState（值对象）。

    visits / value_sum 以「该节点行棋方」视角记账，Q = value_sum / visits。
    children 惰性创建：只有在被选中时才生成对应节点。
    """

    __slots__ = ("prior", "visits", "value_sum", "state", "priors",
                 "legal_idx", "children", "terminal", "terminal_value", "expanded")

    def __init__(self, state: GameState, prior=1.0, terminal=False,
                 terminal_value=0.0):
        self.prior = prior
        self.visits = 0
        self.value_sum = 0.0
        self.state = state
        self.priors = None          # [225] 先验，expand 后填充
        self.legal_idx = None       # [K] 合法动作
        self.children = {}          # action -> MCTSNode（惰性）
        self.terminal = terminal
        self.terminal_value = terminal_value
        self.expanded = False

    @property
    def q(self):
        return self.value_sum / self.visits if self.visits else 0.0

    def child(self, action):
        """按需创建子节点，规则判定复用 GameState.play。"""
        node = self.children.get(action)
        if node is not None:
            return node
        r, c = divmod(action, BOARD_SIZE)
        result = self.state.play(r, c)
        prior = self.priors[action]
        if result.ok:
            state = result.state
            won = state.winner != EMPTY
            node = MCTSNode(state, prior=prior, terminal=won or state.is_over(),
                            terminal_value=-1.0 if won else 0.0)
        else:
            # 合法动作列表与规则不一致才会走到这里：当作和棋叶，不扩散非法手
            node = MCTSNode(self.state, prior=prior, terminal=True,
                            terminal_value=0.0)
        self.children[action] = node
        return node


class MCTS:
    def __init__(self, model, device, c_puct=1.5, n_simulations=200,
                 dirichlet_alpha=0.0, noise_eps=0.0):
        self.model = model
        self.device = device
        self.c_puct = c_puct
        self.n_simulations = n_simulations
        # 噪声仅用于自对弈探索；正式推理保持 0
        self.dirichlet_alpha = dirichlet_alpha
        self.noise_eps = noise_eps

    # ---------- 内部 ----------

    def _evaluate(self, node, legal_mask=None):
        """模型前向：返回 (先验[225], value)。value 是 node.state.player 视角。"""
        board, lm = encode(node.state, legal_mask)
        board = board.to(self.device)
        lm = lm.to(self.device)
        with torch.no_grad():
            logits, value, _ = self.model(board, legal_mask=lm)
        priors = torch.softmax(logits, dim=-1)[0].cpu().numpy().astype(np.float64)
        return priors, float(value.item())

    def _expand(self, node, legal_mask=None):
        """展开节点：记录先验与合法动作，返回该节点价值。"""
        if legal_mask is None:
            legal_mask = node.state.legal_mask()
        priors, value = self._evaluate(node, legal_mask)
        idx = np.nonzero(legal_mask)[0]
        if len(idx) == 0:
            node.terminal = True
            node.terminal_value = 0.0
            node.expanded = True
            return 0.0

        if self.noise_eps > 0 and self.dirichlet_alpha > 0:
            noise = np.random.dirichlet([self.dirichlet_alpha] * len(idx))
            priors[idx] = (1 - self.noise_eps) * priors[idx] + self.noise_eps * noise
        total = priors[idx].sum()
        priors[idx] = priors[idx] / total if total > 0 else 1.0 / len(idx)

        node.priors = priors
        node.legal_idx = idx
        node.expanded = True
        return value

    def _select(self, node):
        """PUCT 选择动作（不创建节点）。"""
        sqrt_n = max(node.visits, 1) ** 0.5
        best_a, best_score = -1, -1e18
        for a in node.legal_idx:
            child = node.children.get(int(a))
            if child is None or child.visits == 0:
                q, n_child = 0.0, 0
            else:
                q, n_child = -child.q, child.visits
            u = self.c_puct * node.priors[a] * sqrt_n / (1 + n_child)
            score = q + u
            if score > best_score:
                best_a, best_score = int(a), score
        return best_a

    # ---------- 对外 ----------

    def search(self, state: GameState, temperature=0.0):
        """搜索并返回 225 维访问分布（归一化）。state 需处于可落子状态。"""
        root = MCTSNode(state)
        self._expand(root)
        if root.terminal or root.legal_idx is None:
            return np.zeros(N_CELLS, dtype=np.float32)

        for _ in range(self.n_simulations):
            node = root
            path = [node]
            while node.expanded and not node.terminal:
                a = self._select(node)
                if a < 0:
                    break
                node = node.child(a)
                path.append(node)
                if not node.expanded and not node.terminal:
                    break
            if node.terminal:
                value = node.terminal_value
            else:
                value = self._expand(node)
            for n in reversed(path):
                n.visits += 1
                n.value_sum += value
                value = -value

        visits = np.zeros(N_CELLS, dtype=np.float64)
        for a, child in root.children.items():
            visits[a] = child.visits
        if visits.sum() == 0:
            return np.asarray(root.priors, dtype=np.float32)
        if temperature <= 0:
            out = np.zeros(N_CELLS, dtype=np.float32)
            out[int(visits.argmax())] = 1.0
            return out
        v = visits ** (1.0 / temperature)
        return (v / v.sum()).astype(np.float32)

    def best_move(self, state: GameState, temperature=0.0):
        probs = self.search(state, temperature)
        return divmod(int(probs.argmax()), BOARD_SIZE)
