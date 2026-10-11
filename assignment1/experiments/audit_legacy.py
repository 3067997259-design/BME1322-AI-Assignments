"""只读重算旧实验；保留原始文件并明确双方计时和重复棋谱。"""
import hashlib
import json
import statistics
from pathlib import Path
from ..gomoku_game import GameState


def audit():
    root=Path(__file__).resolve().parent/"results"
    out=[]
    for path in sorted(root.glob("*.json")):
        data=json.loads(path.read_text(encoding="utf8"))
        if "results" not in data:continue
        times={}; traces=set(); colors={1:0,2:0,0:0};errors=[]
        for result in data["results"]:
            game=GameState(data["config"]["board"],data["config"]["win"])
            trace=[]
            for move in result["moves_log"]:
                times.setdefault(move["impl"],[]).append(move["elapsed_s"])
                try:game.place(move["player"],tuple(move["move"]))
                except (RuntimeError,ValueError) as exc:errors.append(str(exc));break
                trace.append(tuple(move["move"]))
            traces.add(tuple(trace));colors[game.winner]+=1
            actual={0:"draw",1:"black",2:"white"}[game.winner]
            if actual!=result["winner_color"]:errors.append("recorded winner mismatch")
        out.append({"file":path.name,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                    "games":len(data["results"]),"distinct_move_sequences":len(traces),
                    "replayed_winners":colors,"replay_errors":errors,
                    "per_impl":{key:{"calls":len(values),"mean_s":statistics.mean(values),
                                     "max_s":max(values)} for key,values in times.items()}})
    return out


if __name__=="__main__":
    rows=audit()
    target=Path(__file__).resolve().parent/"results/r0/legacy-audit.json"
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(json.dumps(rows,ensure_ascii=False,indent=2))
