"""R1 evidence: fixed-count tactical studies and equal-time paired B1 matches."""
import argparse
import json
import time
from pathlib import Path
from .run_matches import run_session, BASE
from .tactics import cases
from ..mcts_ai import GomokuAI
from ..records import source_identity

def fixed_counts(output):
    result = {"sources": {name: source_identity(BASE/name) for name in
                         ("mcts_ai.py", "mcts_random_ai.py", "experiments/tactics.py")},
              "notes": "Known development fixtures; no heldout strength claim. Root tactical guard enabled only for tactical.",
              "runs": []}
    for policy in ("random", "tactical"):
        for count in (64, 512, 4096):
            for seed in (7, 17, 29):
                for case in cases():
                    ai = GomokuAI(case["player"], len(case["board"]), case["k"],
                                  rollout_policy=policy, seed=seed)
                    start = time.perf_counter()
                    move = ai.search(case["board"], simulations=count)
                    result["runs"].append({
                        "policy": policy, "requested_simulations": count,
                        "seed": seed, "case": case["name"], "move": move,
                        "correct": move in case["expected"], "elapsed_s": time.perf_counter()-start,
                        "diagnostics": ai.search_info})
    output.mkdir(parents=True, exist_ok=True)
    (output/"fixed-count.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--fixed-only",action="store_true")
    parser.add_argument("--output-dir",default=str(BASE/"experiments/results/r1/final"))
    args=parser.parse_args()
    output=Path(args.output_dir)
    if (output/"fixed-count.json").exists():
        raise FileExistsError("R1 evidence already exists; choose a new version/output before rerunning")
    fixed_counts(output)
    if not args.fixed_only:
        for policy,path in (("random",BASE/"mcts_random_ai.py"),("tactical",BASE/"mcts_ai.py")):
            for n,k,budget,games in ((9,4,.2,4),(15,5,.2,4),(15,5,1.,2)):
                summary,file=run_session({"ai_a":str(path),"opponent":"b1","board":n,"win":k,
                    "time":budget,"games":games,"seed":20260930,"split":"development",
                    "output_dir":str(output/policy)})
                print(policy,file,summary,flush=True)

if __name__=="__main__":
    main()
