"""一步胜/防基线；仅运行时检查，无多层搜索。"""
NAME = "Tactical-One-Ply"


class GomokuAI:
    def __init__(self, player_id, board_size, win_length):
        self.player_id, self.n, self.k = player_id, board_size, win_length

    def _wins(self, board, r, c, player):
        for dr, dc in ((0,1),(1,0),(1,1),(1,-1)):
            count = 1
            for sign in (-1,1):
                rr, cc = r+sign*dr, c+sign*dc
                while 0 <= rr < self.n and 0 <= cc < self.n and board[rr][cc] == player:
                    count += 1
                    rr, cc = rr+sign*dr, cc+sign*dc
            if count >= self.k:
                return True
        return False

    def get_move(self, board, last_opponent_move, time_limit):
        moves = [(r,c) for r in range(self.n) for c in range(self.n) if board[r][c] == 0]
        for player in (self.player_id, 3-self.player_id):
            for r,c in moves:
                if self._wins(board,r,c,player):
                    return (r,c)
        return min(moves, key=lambda m: (abs(m[0]-(self.n-1)/2)+abs(m[1]-(self.n-1)/2),m))
