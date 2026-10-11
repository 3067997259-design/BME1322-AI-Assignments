"""Same frozen initialization/rules/seeds; compare full actor collection throughput."""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path
import torch
from assignment1.training.config import load_config
from assignment1.training.coordinator import Coordinator
from assignment1.gomoku_game import GameState

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True)
    p.add_argument("--simulations",type=int,default=32)
    p.add_argument("--wait-ms",type=float,default=0.)
    p.add_argument("--cuda-graphs",action="store_true")
    p.add_argument("--cases",nargs="+",default=None)
    args=p.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    results=[]
    cases=[("cpu-local-4","cpu","local",4),("cuda-local-4","cuda","local",4),
           ("cuda-shared-4","cuda","shared",4),("cuda-shared-8","cuda","shared",8)]
    for name,device,mode,count in cases:
        if args.cases and name not in args.cases:continue
        if device=="cuda" and not torch.cuda.is_available():continue
        cfg=load_config("assignment1/configs/training/mixed.json")
        cfg["rules"]["mix"]={"15x5":1.};cfg["rules"]["eval_names"]=["15x5"]
        cfg["learner"].update(device="cpu",torch_threads=1)
        cfg["resources"].update(actor_mode="process",actor_device=device,max_actors=count,
             actor_torch_threads=1,inference_mode=mode,inference_batch=8,
             inference_cuda_graphs=args.cuda_graphs and mode=="shared",
             inference_wait_ms=args.wait_ms,inference_timeout_s=20.)
        cfg["opponents"].update(self=1.,history=0.,b1=0.)
        cfg["run"].update(max_seconds=120.,max_updates=1,games_per_iteration=8,seed=20260930)
        cfg["search"]["simulations"]=args.simulations
        torch.manual_seed(71)
        coord=Coordinator(cfg,run_dir=out/name)
        try:
            started=time.perf_counter();coord.setup();coord.start_workers()
            startup=time.perf_counter()-started
            specs=[coord._make_game_spec(i) for i in range(8)]
            started=time.perf_counter()
            entries,outcomes,completed=coord._collect(specs)
            elapsed=time.perf_counter()-started
            coord._append_games(outcomes)
            positions=sum(x["count"] for x in entries)
            sims=sum(x.get("simulations",0) for x in outcomes)
            faults=[x for x in outcomes if x.get("fault")]
            for game in outcomes:
                if game.get("fault"):continue
                g=GameState(game["n"],game["k"])
                for move in game["history"]:g.place(move["player"],tuple(move["move"]))
                assert g.winner==game["winner"] and g.game_over
            row={"case":name,"cuda_graphs":args.cuda_graphs,"startup_s":startup,"collection_s":elapsed,"games":completed,
                 "faults":len(faults),"positions":positions,"positions_per_s":positions/elapsed,
                 "simulations":sims,"simulations_per_s":sims/elapsed,
                 "inference":coord.inference_stats}
            results.append(row)
            (out/"summary.json").write_text(json.dumps({"torch":torch.__version__,
                 "gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                 "simulations_per_move":args.simulations,"cases":results,
                 "source_hashes":{f.name:hashlib.sha256(f.read_bytes()).hexdigest()
                         for f in Path("assignment1/training").glob("*.py")}},indent=2),encoding="utf8")
            print(json.dumps(row),flush=True)
        finally:coord.shutdown()

if __name__=="__main__":main()
