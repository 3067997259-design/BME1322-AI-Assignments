"""Measured preflight performance; separate cold inference from cache-hot search.
No permanent training, production configuration edits or dependency installation.
"""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from assignment1.training.config import load_config
from assignment1.training.encoding import encode, legal_action_mask, action_to_rc
from assignment1.training.evaluator import ModelRegistry, Evaluator, SearchAdapter
from assignment1.training.network import build_network
from assignment1.training.puct import search
from assignment1.training.learner import Learner
from assignment1.gomoku_ai import check_win_after_placed

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--out",required=True);args=ap.parse_args()
    dest=Path(args.out);dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():raise FileExistsError(dest)
    cfg=load_config("assignment1/configs/training/mixed.json")
    report={"torch":torch.__version__,"cuda":torch.version.cuda,
            "gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "source_hashes":{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in Path("assignment1/training").glob("*.py")},"measurements":[]}
    def save():
        dest.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    for device,threads in [("cpu",1),("cpu",4)]+([("cuda",1)] if torch.cuda.is_available() else []):
        torch.set_num_threads(threads);torch.manual_seed(11)
        if device=="cuda":torch.cuda.reset_peak_memory_stats()
        net=build_network(cfg["network"]).to(device).eval()
        reg=ModelRegistry(device=device);reg.register("preflight",net)
        evaluator=Evaluator(reg,max_batch=64)
        adapter=SearchAdapter(evaluator,"preflight")
        board=np.zeros((15,15),dtype=np.int8)
        state=encode(board,1,15,5)
        def sync():
            if device=="cuda":torch.cuda.synchronize()
        row={"device":device,"threads":threads,"network":cfg["network"],"inference":[],"search":[]}
        for batch in (1,8,32):
            encoded=np.repeat(state[None],batch,axis=0)
            evaluator.evaluate_encoded(encoded,"preflight");sync()
            times=[]
            for _ in range(5):
                sync();start=time.perf_counter()
                evaluator.evaluate_encoded(encoded,"preflight");sync()
                times.append(time.perf_counter()-start)
            row["inference"].append({"batch":batch,"median_ms":float(np.median(times)*1000),
                                    "positions_per_s":float(batch/np.median(times))})
        for n,k in ((5,3),(15,5)):
            b=np.zeros((n,n),dtype=np.int8)
            for mode in ("cold","warm-repeat"):
                times=[];actual=[];before=copy.deepcopy(evaluator.stats)
                for _ in range(3):
                    if mode=="cold":evaluator.clear_cache()
                    sync();start=time.perf_counter()
                    result=search(b,1,n,k,adapter,simulations=64,rng=np.random.default_rng(42))
                    sync();times.append(time.perf_counter()-start);actual.append(result.simulations_done)
                row["search"].append({"n":n,"k":k,"mode":mode,"simulations":actual,
                       "median_ms":float(np.median(times)*1000),"simulations_per_s":sum(actual)/sum(times),
                       "new_network_states":evaluator.stats["states"]-before["states"],
                       "cache_hits":evaluator.stats["cache_hits"]-before["cache_hits"]})
        # Real masked policy/value optimizer steps, using legal synthetic opening states.
        learner=Learner(net,cfg["learner"],device=device)
        mask=legal_action_mask(board,15);pi=mask.astype(np.float32)/mask.sum()
        data={"states":np.repeat(state[None],32,axis=0),"pis":np.repeat(pi[None],32,axis=0),
              "zs":np.zeros(32,dtype=np.float32),"policy_mask":np.ones(32,dtype=bool),
              "value_mask":np.ones(32,dtype=bool)}
        learner.train_step(data);sync();times=[]
        for _ in range(5):
            sync();start=time.perf_counter();metrics=learner.train_step(data);sync()
            times.append(time.perf_counter()-start)
        row["learner"]={"batch":32,"positions_per_s":160/sum(times),"last_metrics":metrics,
                        "synthetic_states":True}
        if device=="cuda":row["peak_allocated_mib"]=torch.cuda.max_memory_allocated()/2**20
        report["measurements"].append(row);save();print(json.dumps(row),flush=True)
    # Representative real 15x15 self-play trajectory, direct CPU/GPU context.
    # This does NOT imply production spawn actors honor the device configuration.
    report["trajectory"]=[]
    for device in ("cpu","cuda") if torch.cuda.is_available() else ("cpu",):
        torch.set_num_threads(1);torch.manual_seed(11)
        net=build_network(cfg["network"]).to(device).eval()
        reg=ModelRegistry(device=device);reg.register("trajectory",net)
        ev=Evaluator(reg);adapter=SearchAdapter(ev,"trajectory")
        b=np.zeros((15,15),dtype=np.int8);side=1;history=[];start=time.perf_counter()
        rng=np.random.default_rng(13);winner=None
        while time.perf_counter()-start<40:
            result=search(b,side,15,5,adapter,simulations=16,rng=rng,
                          temperature=1 if len(history)<10 else 0)
            r,c=action_to_rc(result.action);b[r,c]=side
            history.append({"player":side,"move":[r,c],"simulations":result.simulations_done,
                            "seconds":result.elapsed_s})
            if check_win_after_placed(b,r,c,side,5):winner=side;break
            if not (b==0).any():winner=0;break
            side=3-side
        elapsed=time.perf_counter()-start
        row={"device":device,"threads":1,"n":15,"k":5,"simulations_per_move":16,
             "moves":len(history),"elapsed_s":elapsed,"winner":winner,
             "completed":winner is not None,"positions_per_s":len(history)/elapsed,
             "history":history,"evaluator_stats":ev.stats}
        report["trajectory"].append(row);save()
        print("trajectory",device,len(history),elapsed,winner,flush=True)

if __name__=="__main__":main()
