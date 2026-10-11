"""Read-only frozen-weight diagnostics; NEVER calls run/train_step/backward.

All stage artifacts are temporary. Permanent evidence goes under experiments,
and every historic run file is checked against the pre-edit freeze manifest.
"""
import hashlib
import json
import tempfile
import time
from dataclasses import replace
from pathlib import Path
import numpy as np
import psutil
import torch

from assignment1.training.b1_stage import B1Stage
from assignment1.training.config import load_config
from assignment1.training.evaluator import Evaluator, ModelRegistry, SearchAdapter
from assignment1.training.puct import search
from assignment1.training.samples import read_shard

OUT=Path('assignment1/experiments/results/b1-strategy-fixes')


def frozen_check():
    before=json.loads((OUT/'frozen-before.json').read_text(encoding='utf8'))
    changed=[]
    for name,stat in before['file_stats'].items():
        path=Path(name)
        if not path.exists() or {'size':path.stat().st_size,'mtime_ns':path.stat().st_mtime_ns} != stat:
            changed.append(name)
    hashes=[]
    for name,digest in before['important_sha256'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:hashes.append(name)
    new=sorted(str(p) for p in Path('assignment1/runs').rglob('*')
               if p.is_file() and str(p) not in before['file_stats'])
    return {'files_checked':len(before['file_stats']),'hashes_checked':len(before['important_sha256']),
            'changed_files':changed,'changed_hashes':hashes,'new_run_files':new,
            'passed':not changed and not hashes and not new}


def main():
    torch.set_num_threads(1)
    report={'scope':'frozen-weight engineering diagnostics, no learner updates',
            'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),'tactics':[]}
    live=json.loads(Path('assignment1/runs/b1-opponent-pilot-01/live.json').read_text(encoding='utf8'))
    seed=live['dir'];registry=ModelRegistry(device='cuda')
    registry.load(live['path'],model_id='frozen702');adapter=SearchAdapter(Evaluator(registry),'frozen702')
    historical=json.loads(Path('assignment1/experiments/results/b1-strategy-review/tactical-diagnostic.json').read_text(encoding='utf8'))
    targets={'b1-opponent-stage-u654-g2039-5','b1-opponent-stage-u655-g2042-0'}
    for case in historical['tactics']:
        if case['game_id'] not in targets:continue
        for sims in (32,128):
            result=search(np.array(case['board'],dtype=np.int8),case['player'],15,5,adapter,
                          simulations=sims,rng=np.random.default_rng(0))
            record={'game_id':case['game_id'],'ply':case['ply'],'simulations':sims,
                    'expected':case['good'],'action':result.action,'complete':result.complete,
                    'visits':int(result.visits.sum()),'pi_present':result.pi is not None,
                    'passed':result.action in case['good'] and result.complete}
            report['tactics'].append(record)
    cfg=load_config('assignment1/configs/training/b1-opponent-stage-v2.json')
    cfg['search']['simulations']=8
    cfg['run'].update(max_updates=0,max_seconds=120.,max_wall_seconds=0.)
    cfg['resources']['max_actors']=6
    children_before={p.pid for p in psutil.Process().children(recursive=True)}
    with tempfile.TemporaryDirectory(prefix='gomoku-b1-fixes-') as td:
        stage=B1Stage(cfg,teacher_run='assignment1/runs/b1-cloning-final-acceptance',
                      seed_checkpoint=seed,run_dir=Path(td)/'stage').setup()
        try:
            weights={k:v.detach().cpu().clone() for k,v in stage.net.state_dict().items()}
            stage.start_workers()
            specs=[]
            for i,(n,k) in enumerate([(5,3),(5,3),(9,4),(9,4),(15,5),(15,5)]):
                spec=stage._make_game_spec(i)
                # Empty-board diagnostic isolates engine/controller plumbing.
                specs.append(replace(spec,n=n,k=k,opening_moves=(),opening_family='diagnostic:empty'))
            start=time.perf_counter()
            entries,outcomes,count=stage._collect(specs)
            samples=[s for entry in entries for s in read_shard(stage.shards_dir/entry['file'])]
            report['sampling']={'requested':6,'completed_jobs':count,'games':outcomes,
                                'elapsed_s':time.perf_counter()-start,'positions':len(samples),
                                'teacher_advice':sum(s['source']=='teacher' for s in samples),
                                'value_semantics':sorted({s['search'].get('value_semantics','teacher') for s in samples}),
                                'inference':stage.inference_server.snapshot(),
                                'learner_updates':stage.learner.updates,
                                'optimizer_empty':not stage.learner.optimizer.state_dict()['state'],
                                'weights_unchanged':all(torch.equal(v,stage.net.state_dict()[key].detach().cpu())
                                                        for key,v in weights.items()),
                                'validation_exclusions':stage.excluded_positions}
        finally:stage.shutdown()
    report['new_child_processes_alive']=[p.pid for p in psutil.Process().children(recursive=True)
                                         if p.pid not in children_before and p.is_running()]
    report['frozen']=frozen_check()
    sample=report['sampling']
    report['passed']=(len(report['tactics'])==4 and all(t['passed'] for t in report['tactics'])
                      and sample['learner_updates']==0 and sample['optimizer_empty'] and sample['weights_unchanged']
                      and len(sample['games'])==6 and all(not g.get('fault') for g in sample['games'])
                      and sample['inference']['errors']==0 and report['frozen']['passed']
                      and not report['new_child_processes_alive'])
    (OUT/'frozen-weight-diagnostics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k!='sampling'},ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in sample.items() if k!='games'},ensure_ascii=False,indent=2))
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
