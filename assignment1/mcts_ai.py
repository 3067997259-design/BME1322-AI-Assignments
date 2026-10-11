"""R1 standalone UCT: random/tactical rollouts, no network or external dependency.

Each child stores reward from the player who chose its incoming move.
The tree is rebuilt for every request. No candidate pruning, rollout truncation,
transposition table or learned evaluation. Timed-out simulations are discarded.
"""
import math
import random
import time

NAME = "R1-UCT-Tactical"
DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))


class Deadline(Exception):
    pass


def wins(board, move, side, k):
    r, c = move
    n = len(board)
    for dr, dc in DIRECTIONS:
        count = 1
        for sign in (-1, 1):
            rr, cc = r + sign * dr, c + sign * dc
            while 0 <= rr < n and 0 <= cc < n and board[rr][cc] == side:
                count += 1
                rr += sign * dr
                cc += sign * dc
        if count >= k:
            return True
    return False


class Node:
    __slots__ = ("side", "move", "children", "untried", "n", "w", "terminal")

    def __init__(self, side, moves, move=None, terminal=None):
        self.side = side  # player to move AFTER the incoming edge
        self.move = move
        self.children = []
        self.untried = list(moves)
        self.n = 0
        self.w = 0.0
        self.terminal = terminal  # None, draw=0, or winning color

    @property
    def q(self):
        return self.w / self.n if self.n else 0.0


class GomokuAI:
    def __init__(self, player_id, board_size, win_length, *,
                 rollout_policy="tactical", seed=None, exploration=math.sqrt(2),
                 max_nodes=20000):
        if (any(type(x) is not int for x in (player_id, board_size, win_length))
                or player_id not in (1, 2) or not 3 <= win_length <= board_size):
            raise ValueError("invalid player/N/K")
        if rollout_policy not in ("random", "tactical"):
            raise ValueError("invalid rollout policy")
        if not math.isfinite(exploration) or exploration < 0:
            raise ValueError("invalid exploration")
        if type(max_nodes) is not int or max_nodes < 2:
            raise ValueError("max_nodes must be >= 2")
        self.player, self.n, self.k = player_id, board_size, win_length
        self.policy, self.exploration = rollout_policy, exploration
        # Worker random.seed controls this draw; explicit seed supports fixed-count studies.
        self.rng = random.Random(random.getrandbits(64) if seed is None else seed)
        self.max_nodes = max_nodes
        self.search_info = {}
        self.root = None
        self.deadline = math.inf

    def _check(self):
        if time.perf_counter() >= self.deadline:
            raise Deadline()

    def _forcing(self, board, moves, side):
        """Scan all legal points. Own wins take priority over opponent threats."""
        blocks = []
        for move in moves:
            self._check()
            r, c = move
            board[r][c] = side
            try:
                if wins(board, move, side, self.k):
                    return [move], "win"
            finally:
                board[r][c] = 0
            board[r][c] = 3 - side
            try:
                if wins(board, move, 3 - side, self.k):
                    blocks.append(move)
            finally:
                board[r][c] = 0
        return blocks, "block" if blocks else None

    def _rollout(self, board, moves, side):
        moves = list(moves)
        while moves:
            self._check()
            forced = self._forcing(board, moves, side)[0] if self.policy == "tactical" else []
            move = self.rng.choice(forced or moves)
            moves.remove(move)
            board[move[0]][move[1]] = side
            if wins(board, move, side, self.k):
                return side
            side = 3 - side
        return 0

    def _select(self, node):
        log_n = math.log(max(1, node.n))
        def score(child):
            if not child.n:
                return math.inf
            return child.q + self.exploration * math.sqrt(log_n / child.n)
        # Seeded randomized tie-breaking avoids systematic coordinate preference.
        best = max(score(child) for child in node.children)
        return self.rng.choice([child for child in node.children if score(child) == best])

    @staticmethod
    def _backup(path, winner):
        for node in path:
            node.n += 1
            actor = 3 - node.side
            node.w += 0 if winner == 0 else (1 if winner == actor else -1)

    def _simulate(self, original):
        board = [row[:] for row in original]
        node, path = self.root, [self.root]
        while node.terminal is None:
            self._check()
            if node.untried and self.node_count < self.max_nodes:
                idx = self.rng.randrange(len(node.untried))
                move = node.untried.pop(idx)
                side = node.side
                board[move[0]][move[1]] = side
                remaining = [(r, c) for r in range(self.n) for c in range(self.n)
                             if board[r][c] == 0]
                terminal = side if wins(board, move, side, self.k) else (0 if not remaining else None)
                child = Node(3-side, remaining if terminal is None else [], move, terminal)
                node.children.append(child)
                self.node_count += 1
                node = child
                path.append(node)
                break
            if node.untried:  # memory cap: evaluate here, don't silently omit unexpanded actions
                break
            if not node.children:
                break
            child = self._select(node)
            board[child.move[0]][child.move[1]] = node.side
            node = child
            path.append(node)
        winner = node.terminal
        if winner is None:
            moves = [(r, c) for r in range(self.n) for c in range(self.n) if board[r][c] == 0]
            winner = self._rollout(board, moves, node.side)
        self._backup(path, winner)

    def get_move(self, board, last_move, time_limit):
        return self.search(board, time_limit=time_limit)

    def search(self, board, *, time_limit=None, simulations=None):
        """Fixed simulations (no deadline) or wall time; combined limits stop at either."""
        if simulations is not None and (type(simulations) is not int or simulations < 1):
            raise ValueError("simulations must be positive")
        if time_limit is None and simulations is None:
            raise ValueError("a budget is required")
        if time_limit is not None and (not math.isfinite(time_limit) or time_limit <= 0):
            raise ValueError("time_limit must be finite and positive")
        start = time.perf_counter()
        self.deadline = start + .9*time_limit if time_limit is not None else math.inf
        if len(board) != self.n or any(len(row) != self.n for row in board):
            raise ValueError("invalid board shape")
        grid = [[int(x) for x in row] for row in board]
        if any(x not in (0, 1, 2) for row in grid for x in row):
            raise ValueError("invalid cell")
        moves = [(r, c) for r in range(self.n) for c in range(self.n) if grid[r][c] == 0]
        if not moves:
            raise ValueError("no legal move")
        chosen = min(moves, key=lambda m: (abs(m[0]-self.n//2)+abs(m[1]-self.n//2), m))
        self.root = Node(self.player, moves)
        self.node_count = 1
        completed = 0
        reason = "search"
        try:
            # Explicit root tactical guard in enhanced variant only.
            forced, why = self._forcing(grid, moves, self.player) if self.policy == "tactical" else ([], None)
            if forced:
                chosen = self.rng.choice(forced)
                reason = "root_" + why
            else:
                while simulations is None or completed < simulations:
                    self._check()
                    self._simulate(grid)
                    completed += 1
                    if self.node_count >= self.max_nodes:
                        reason = "node_limit"
                        break
        except Deadline:
            reason = "deadline"
        finally:
            visited = [child for child in self.root.children if child.n]
            if completed and reason in ("search", "deadline", "node_limit"):
                best = max(child.n for child in visited)
                chosen = self.rng.choice([child.move for child in visited if child.n == best])
            self.search_info = {
                "algorithm": "UCT", "rollout": self.policy,
                "root_tactical_guard": self.policy == "tactical",
                "simulations": completed, "nodes": self.node_count,
                "node_limit": self.max_nodes, "exploration": self.exploration,
                "elapsed_s": time.perf_counter()-start, "decision": reason,
                "root": [{"move": list(ch.move), "visits": ch.n, "q": ch.q}
                         for ch in sorted(self.root.children, key=lambda x: (-x.n, x.move))[:16]],
                "root_legal_count": len(moves), "root_expanded": len(self.root.children),
                "root_visited": len(visited),
            }
            self.deadline = math.inf
            self.last_search_info = self.search_info
        return chosen
