"""固定的战术回归集；期望来自一步规则或小残局穷举，不来自被测 AI。"""
import argparse
import json
from pathlib import Path
from ..ai_runner import load_ai
from ..gomoku_ai import legal_moves, winning_moves

TEACHING = [[1,0,0,2,0],[2,2,1,0,2],[1,1,2,0,1],[2,0,1,0,2],[1,0,0,2,1]]


def cases():
    result = [{"name":"teaching-forced-win", "board":TEACHING, "k":3,
               "player":1, "expected":[(3,3)], "proof":"exhaustive-small-endgame"}]
    # 边界唯一防点：行尾的胜点在字典序候选截断之后。
    for n,k in ((5,3),(9,4),(15,5),(15,6)):
        board = [[0]*n for _ in range(n)]
        for c in range(n-k,n-1):
            board[n-1][c] = 2
        board[n-1][n-k-1] = 1
        for c in range(k-2):
            board[0][c*2] = 1
        for player in (1,2):
            variant = [row[:] for row in board]
            if player == 2:
                variant = [[3-x if x else 0 for x in row] for row in variant]
                variant[1][0] = 1  # 黑先行，补一个不影响底边威胁的黑子。
            result.append({"name":f"edge-block-{n}-{k}-p{player}", "board":variant,
                           "k":k,"player":player,"expected":[(n-1,n-1)],"proof":"unique-immediate-defense"})
    board = [[0]*9 for _ in range(9)]
    for c in (3,4,6,7): board[8][c] = 1
    for r,c in ((0,0),(0,2),(1,5),(2,7)): board[r][c] = 2
    result.append({"name":"broken-four-win", "board":board,"k":5,"player":1,
                   "expected":[(8,5)],"proof":"immediate-win"})
    return result


def evaluate_file(path, budget=0.2):
    cls, name = load_ai(path)
    results = []
    for case in cases():
        board = [row[:] for row in case["board"]]
        ai = cls(case["player"],len(board),case["k"])
        move = ai.get_move(board,None,budget)
        results.append({"case":case["name"],"move":move,
                        "correct": move in case["expected"] and board == case["board"],
                        "proof":case["proof"]})
    return {"name":name,"correct":sum(r["correct"] for r in results),
            "total":len(results),"cases":results}


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("ai")
    args=p.parse_args()
    print(json.dumps(evaluate_file(args.ai),ensure_ascii=False,indent=2))
