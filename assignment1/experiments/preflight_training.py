"""Read-only preflight of training implementation; writes isolated audit evidence.
No production training modules are modified. Exit status is 2 when blockers reproduce.
"""
import argparse
import copy
import hashlib
import json
import platform
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from assignment1.training.config import load_config
from assignment1.training.coordinator import Coordinator
from assignment1.training.evaluation import EvaluationStateMachine, PairResult, run_pair_eval
from assignment1.training.evaluator import ModelRegistry
from assignment1.training.network import state_dict_hash
from assignment1.tests.training.test_data import sample

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",required=True)
    args=ap.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    cfg=load_config("assignment1/configs/training/smoke.json")
    cfg["learner"]["device"]="cpu"
    cfg["network"]={"channels":16,"blocks":1,"groups":4,"value_hidden":32}
    report={"environment":{"python":sys.version,"executable":sys.executable,
              "torch":torch.__version__,"cuda_build":torch.version.cuda,"cuda_available":torch.cuda.is_available(),
              "gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              "platform":platform.platform()},
            "source_hashes":{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in Path("assignment1/training").glob("*.py")},"checks":{}}
    checks=report["checks"]
    def record(key,observed,expected,failed):
        checks[key]={"observed":observed,"expected":expected,"blocker_reproduced":bool(failed)}
        print(key,checks[key],flush=True)
    strong=PairResult(wins=16,pair_scores=[1.]*8)
    decision,reason=EvaluationStateMachine(cfg["evaluation"]).on_screen(strong,PairResult())
    record("strong_screen_never_confirms",{"decision":decision,"reason":reason},"confirm for promotion evidence",decision!="confirm")
    with patch("assignment1.training.evaluation.play_eval_game",return_value=(1,None)):
        pairs=run_pair_eval(None,rules=[{"n":5,"k":3}],candidate={},opponent={},
                            openings_per_rule=4,search_cfg={},seed=123)
    record("bootstrap_unit",{"games":pairs.games,"scores":pairs.pair_scores},"4 pair means [0.5]*4",len(pairs.pair_scores)!=4)
    coord=Coordinator(copy.deepcopy(cfg),run_dir=out/"isolated-run").setup()
    try:
        initial=coord.accepted
        reg=ModelRegistry()
        reg.load(initial["path"],model_id="first")
        reg.load(initial["path"],model_id="second")
        record("same_file_new_model_alias",{"first":reg.get("first") is not None,"second":reg.get("second") is not None},
               "both model IDs resolve",reg.get("second") is None)
        coord.replay.save_and_add(coord.shards_dir,[sample("self",game_id="self")],
                                 checkpoint_id=initial["checkpoint_id"],name_hint="self")
        coord.replay.save_and_add(coord.shards_dir,[sample("matchup",game_id="matchup")],
                                 checkpoint_id=initial["checkpoint_id"],name_hint="matchup")
        batch=coord.replay.sample_batch(256,coord.rng)
        sources={s:sum(m["source"]==s for m in batch["meta"]) for s in ("self","matchup")}
        record("matchup_ignored_by_default",sources,"both sources participate",sources["matchup"]==0)
        old=state_dict_hash(coord.net)
        coord.learner.train_step(batch)
        new=state_dict_hash(coord.net)
        spec=coord._make_game_spec(0)
        record("actors_still_use_initial_accepted",{"weights_changed":old!=new,
               "sample_version":spec.self_version,"initial_version":initial["checkpoint_id"],
               "learner_updates":coord.learner.updates},
               "bounded candidate publications, not permanent initial model",old!=new and spec.self_version==initial["checkpoint_id"])
        latest=coord._checkpoint(accept=False)
        # Explicit resume of initial checkpoint should restore update zero.
        resumed=Coordinator(copy.deepcopy(cfg),run_dir=coord.run_dir,resume_from=Path(initial["path"])).setup()
        record("explicit_resume_ignored",{"requested_update":0,"restored_update":resumed.learner.updates},
               "restore explicitly requested checkpoint",resumed.learner.updates!=0)
        resumed.shutdown()
        before=coord.replay.total_positions
        coord._rollback(PairResult(wins=0,losses=4,pair_scores=[0.,0.]))
        record("rollback_to_empty_replay",{"before":before,"after":coord.replay.total_positions,
               "quarantine_files":len(list(coord.quarantine_dir.glob("*")))},
               "zero replay samples, failed branch files isolated",coord.replay.total_positions!=0)
    finally:
        coord.shutdown()
    # Test the nonempty rollback path separately.
    coord=Coordinator(copy.deepcopy(cfg),run_dir=out/"nonempty-rollback").setup()
    try:
        coord.replay.save_and_add(coord.shards_dir,[sample(game_id="keep")],
                                 checkpoint_id=coord.accepted["checkpoint_id"],name_hint="keep")
        with torch.no_grad():
            next(coord.net.parameters()).add_(0.001)
        coord.learner.updates = 1
        coord._checkpoint(accept=True)
        failed=coord.replay.save_and_add(coord.shards_dir,[sample(game_id="drop")],
                                 checkpoint_id=coord.accepted["checkpoint_id"],name_hint="drop")
        coord._rollback(PairResult(wins=0,losses=4,pair_scores=[0.,0.]))
        record("rollback_file_isolation",{"positions":coord.replay.total_positions,
               "bad_file_still_active":(coord.shards_dir/failed["file"]).exists(),
               "bad_file_quarantined":(coord.quarantine_dir/failed["file"]).exists()},
               "failed file moved to quarantine",(coord.shards_dir/failed["file"]).exists())
    finally:coord.shutdown()
    report["blockers"]=sum(x["blocker_reproduced"] for x in checks.values())
    (out/"audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    return 2 if report["blockers"] else 0

if __name__=="__main__":
    raise SystemExit(main())
