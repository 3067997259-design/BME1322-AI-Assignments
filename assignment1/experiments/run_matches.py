"""R0 配对评估：独立 worker、开局交换先后手、单方计时、源码哈希、可重放棋谱。"""
import argparse
import hashlib
import json
import math
import platform
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from ..ai_runner import AIWorker, AILoadError
from ..gomoku_game import GameState
from ..records import make_record, replay_record, source_identity

BASE = Path(__file__).resolve().parents[1]
PATHS = {"b1": BASE/"baselines/b1/gomoku_ai.py", "b0": BASE/"baselines/b0/gomoku_ai.py",
         "random": BASE/"random_ai.py", "tactical": BASE/"baselines/tactical_ai.py",
         "mcts": BASE/"mcts_ai.py", "mcts-random": BASE/"mcts_random_ai.py"}

def canonical(board):
    variants=[]
    grid=[row[:] for row in board]
    for _ in range(4):
        variants.extend([tuple(x for row in grid for x in row),
                         tuple(x for row in grid for x in reversed(row))])
        grid=[list(row) for row in zip(*grid[::-1])]
    return min(variants)

def opening_pool(n,k):
    """固定生成 12 个不对称重复的合法开局；开发/保留集互不相交。"""
    rng=random.Random(918273+n*101+k)
    entries=[]; seen=set()
    while len(entries)<12:
        g=GameState(n,k); moves=[]
        length=(2,4,6)[len(entries)%3]
        for _ in range(length):
            empty=g.legal()
            if not moves:
                choices=[(n//2,n//2)]
            else:
                choices=[m for m in empty if any(max(abs(m[0]-r),abs(m[1]-c))<=2 for r,c in moves)]
            move=rng.choice(choices)
            g.place(g.current_player,move);moves.append(move)
            if g.game_over:break
        key=canonical(g.board)
        if not g.game_over and key not in seen:
            seen.add(key)
            entries.append({"id":len(entries),"moves":moves,
                            "family":hashlib.sha256(repr(key).encode()).hexdigest()})
    return entries

def summarize(games):
    out={}
    for label in ("A","B"):
        rows=[a for g in games for a in g["attempts"] if a["impl"]==label]
        times=[r["elapsed_s"] for r in rows if r["elapsed_s"] is not None]
        colors={str(c):{"win":0,"lose":0,"draw":0} for c in (1,2)}
        wins=losses=draws=faults=0
        for g in games:
            color=next(int(c) for c,v in g["labels"].items() if v==label)
            winner=g["record"]["outcome"]["winner"]
            key="draw" if winner==0 else "win" if winner==color else "lose"
            colors[str(color)][key]+=1
            wins+=key=="win";losses+=key=="lose";draws+=key=="draw"
            faults+=g.get("fault_impl")==label
        count=len(games)
        # 描述性二项区间：配对及重复开局不独立，不作为显著性检验。
        p=wins/count if count else 0
        z=1.96; den=1+z*z/count if count else 1
        center=(p+z*z/(2*count))/den if count else 0
        half=z*math.sqrt(p*(1-p)/count+z*z/(4*count*count))/den if count else 0
        out[label]={"wins":wins,"losses":losses,"draws":draws,"faults":faults,
                    "per_color":colors,"win_rate":p,
                    "win_rate_wilson95_descriptive":[max(0,center-half),min(1,center+half)],
                    "calls":len(rows),"mean_s":statistics.mean(times) if times else None,
                    "p95_s":sorted(times)[max(0,math.ceil(len(times)*.95)-1)] if times else None,
                    "max_s":max(times) if times else None,
                    "mean_completed_depth":statistics.mean([r["search_info"]["completed_depth"]
                        for r in rows if isinstance(r.get("search_info"),dict)
                        and "completed_depth" in r["search_info"]]) if any(
                            isinstance(r.get("search_info"),dict) and "completed_depth" in r["search_info"]
                            for r in rows) else None}
    return out

def play_game(paths,labels,n,k,budget,opening,seed,gid,init_timeout_s=30.0):
    game=GameState(n,k)
    for move in opening["moves"]:
        game.place(game.current_player,tuple(move))
        game.history[-1]["impl"]="opening"
    metadata={"time_limit_s":budget,"seed":seed,"opening":opening,"players":{}}
    workers={}; attempts=[]; fault_impl=None
    try:
        for side in (1,2):
            metadata["players"][str(side)]={"label":labels[side],"source":source_identity(paths[side])}
            try:
                workers[side]=AIWorker(paths[side],side,n,k,budget,gid,
                                       init_timeout_s=init_timeout_s,seed=seed)
                metadata["players"][str(side)]["name"]=workers[side].name
            except (AILoadError,OSError) as exc:
                metadata["failure_player"]=side
                fault_impl=labels[side]
                game.force_end("exception",winner=3-side,detail=f"initialization: {exc}")
                break
        while not game.game_over:
            side=game.current_player
            worker=workers[side]
            turn=game.moves+1
            worker.send_move(game.board,game.last_move_by[3-side],budget,gid,turn)
            while True:
                result=worker.try_result(gid,turn)
                if result is not None:break
                time.sleep(.002)
            attempts.append({"player":side,"impl":labels[side],"move":result.move,
                             "elapsed_s":result.elapsed,"kind":result.kind,
                             "error":result.error_text,"search_info":result.search_info})
            if result.kind!="ok":
                fault_impl=labels[side];metadata["failure_player"]=side
                reason={"illegal":"illegal_move","timeout":"timeout"}.get(result.kind,"exception")
                game.force_end(reason,winner=3-side,detail=result.error_text or "")
                break
            game.place(side,result.move,elapsed_s=result.elapsed,search_info=result.search_info)
            game.history[-1]["impl"]=labels[side]
    finally:
        for worker in workers.values():worker.shutdown()
    record=make_record(game,metadata)
    replay_record(record)
    return {"labels":{str(c):label for c,label in labels.items()},"record":record,
            "attempts":attempts,"fault_impl":fault_impl}

def run_session(cfg):
    n,k,budget=cfg["board"],cfg["win"],cfg["time"]
    count,seed=cfg["games"],cfg["seed"]
    if count<2 or count%2:raise ValueError("games must be positive paired even count")
    if not 3<=k<=n or not math.isfinite(budget) or budget<=0:raise ValueError("invalid N/K/time")
    a=Path(cfg.get("ai_a") or PATHS["b1"]).resolve()
    opponent=cfg.get("opponent","b0")
    b=Path(cfg.get("ai_b") or (PATHS["b1"] if opponent=="self" else PATHS[opponent])).resolve()
    split=cfg.get("split","development")
    pool=opening_pool(n,k)
    selected=pool[:6] if split=="development" else pool[6:]
    result={"schema_version":2,"config":{"board":n,"win":k,"time":budget},
            "seed":seed,"split":split,"requested_games":count,
            "implementations":{"A":source_identity(a),"B":source_identity(b)},
            "meta":{"python":sys.version,"platform":platform.platform(),
                    "argv":sys.argv,"time":datetime.now(timezone.utc).isoformat(),
                    "source_hashes":{str(p.relative_to(BASE)):source_identity(p)["sha256"]
                        for p in sorted(BASE.rglob("*.py"))
                        if "baselines" not in p.parts and "tests" not in p.parts}},
            "games":[],"summary":{},
            "limitations":"墙钟预算会使搜索深度受负载影响；配对/重复开局相关，区间仅作描述。"}
    root=Path(cfg.get("output_dir") or BASE/"experiments/results/r0")
    root.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output=root/f"{opponent}_n{n}_k{k}_t{budget}_{split}_{stamp}.json"
    for idx in range(count):
        pair=idx//2
        opening=selected[pair%len(selected)]
        labels={1:"A",2:"B"} if idx%2==0 else {1:"B",2:"A"}
        paths={side:a if label=="A" else b for side,label in labels.items()}
        game=play_game(paths,labels,n,k,budget,opening,seed+pair,idx+1,
                       init_timeout_s=float(cfg.get("init_timeout",30.0)))
        result["games"].append(game)
        result["summary"]=summarize(result["games"])
        result["completed_games"]=len(result["games"])
        result["distinct_opening_families"]=len({g["record"]["metadata"]["opening"]["family"] for g in result["games"]})
        output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
        print(f'{idx+1}/{count}: A={labels} winner={game["record"]["outcome"]["winner"]} reason={game["record"]["outcome"]["reason"]}',flush=True)
    return result["summary"],str(output)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--opponent",choices=["random","self","b0","b1","tactical","mcts","mcts-random"],default="b0")
    p.add_argument("--ai-a");p.add_argument("--ai-b")
    p.add_argument("--board",type=int,default=9);p.add_argument("--win",type=int,default=4)
    p.add_argument("--time",type=float,default=.2);p.add_argument("--games",type=int,default=4)
    p.add_argument("--seed",type=int,default=20260929)
    p.add_argument("--split",choices=["development","heldout"],default="development")
    p.add_argument("--init-timeout",type=float,default=30.0,
                   help="AI 初始化超时（秒）。torch 类 AI 仅 import torch 在本机就约 5s，"
                        "沿用 ai_runner 的 5s 默认会把它们全部判成初始化故障。")
    p.add_argument("--output-dir")
    summary,path=run_session(vars(p.parse_args(argv)))
    print(path)
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
