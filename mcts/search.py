"""推理端 MCTS：模型 policy 当先验（PUCT），value 当叶子评估。

只用于推理增强，不参与训练（区别于 AlphaZero 训练端 MCTS）。
规则正确性由代码保证：落子合法性、成五判定都在树内检查。

效率设计：子节点惰性创建——展开时只记录先验和合法动作，
被选中时才真正建节点、拷贝棋盘，避免每次展开都建 225 个子节点。

用法：
    mcts = MCTS(model, device, n_simulations=200)
    probs = mcts.search(env)          # 225 维访问次数分布
    move = probs.argmax()
"""
import numpy as np
import torch

from env.board import BOARD_SIZE, EMPTY
from data.dataset import to_perspective

N_CELLS = BOARD_SIZE * BOARD_SIZE
DIRS = ((0, 1), (1, 0), (1, 1), (1, -1))


def _is_win(board, r, c):
    """board[r,c] 落子后是否成五。"""
    color = board[r, c]
    for dr, dc in DIRS:
        n = 1
        for sign in (1, -1):
            rr, cc = r + dr * sign, c + dc * sign
            while (0 <= rr < BOARD_SIZE and 0 <= cc < BOARD_SIZE
                   and board[rr, cc] == color):
                n += 1
                rr += dr * sign
                cc += dc * sign
        if n >= 5:
            return True
    return False


class MCTSNode:
    """局面节点。

    visits / value_sum 以「该节点行棋方」视角记账，Q = value_sum / visits。
    children 惰性创建：只有在被选中时才生成对应节点。
    """

    __slots__ = ("prior", "visits", "value_sum", "board", "player",
                 "priors", "legal_idx", "children",
                 "terminal", "terminal_value", "expanded")

    def __init__(self, board, player, prior=1.0, terminal=False, terminal_value=0.0):
        self.prior = prior
        self.visits = 0
        self.value_sum = 0.0
        self.board = board
        self.player = player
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
        """按需创建子节点。"""
        node = self.children.get(action)
        if node is not None:
            return node
        r, c = divmod(action, BOARD_SIZE)
        board = self.board.copy()
        board[r, c] = self.player
        if _is_win(board, r, c):
            node = MCTSNode(board, 3 - self.player, prior=self.priors[action],
                            terminal=True, terminal_value=-1.0)
        else:
            node = MCTSNode(board, 3 - self.player, prior=self.priors[action])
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
        """模型前向：返回 (先验[225], value)。value 是 node.player 视角。"""
        pb = to_perspective(node.board, node.player)
        x = torch.from_numpy(pb.astype(np.int64))[None].to(self.device)
        if legal_mask is None:
            legal_mask = (pb.reshape(-1) == EMPTY)
        lm = torch.from_numpy(legal_mask[None]).to(self.device)
        with torch.no_grad():
            logits, value, _ = self.model(x, legal_mask=lm)
        priors = torch.softmax(logits, dim=-1)[0].cpu().numpy().astype(np.float64)
        return priors, float(value.item())

    def _expand(self, node, legal_mask=None):
        """展开节点：记录先验与合法动作，返回该节点价值。"""
        priors, value = self._evaluate(node, legal_mask=legal_mask)
        legal = (legal_mask if legal_mask is not None
                 else node.board.reshape(-1) == EMPTY)
        idx = np.nonzero(legal)[0]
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

    def search(self, env, temperature=0.0):
        """搜索并返回 225 维访问分布（归一化）。env 需处于可落子状态。"""
        root = MCTSNode(env.board.copy(), env.current_player)
        # 根节点用含禁手的合法掩码
        self._expand(root, legal_mask=env.legal_mask())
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

    def best_move(self, env, temperature=0.0):
        probs = self.search(env, temperature)
        return divmod(int(probs.argmax()), BOARD_SIZE)
