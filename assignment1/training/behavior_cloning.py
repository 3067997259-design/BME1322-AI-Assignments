"""B1 behavior cloning with frozen, D4-disjoint development validation data.

This is policy pretraining, not proof of playing strength. Random opening moves
are never teacher targets. The value head is not optimized during cloning.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from .actors import GameSpec
from .checkpoints import _atomic_write_text
from .encoding import transform_board, transform_mask, transform_action, transform_move
from .learner import derive_mask
from .samples import read_shard, write_shard


def state_key(sample):
    n, k = sample['n'], sample['k']
    own = sample['state'][0,:n,:n]
    other = sample['state'][1,:n,:n]
    board = (own + 2*other).astype(np.int8)
    canonical = min(transform_board(board,n,sym).tobytes() for sym in range(8))
    return hashlib.sha256(bytes([n,k])+canonical).hexdigest()


def opening_key(moves,n,k):
    canonical=min(tuple(transform_move(r,c,n,sym) for r,c in moves) for sym in range(8))
    return hashlib.sha256(repr((n,k,canonical)).encode()).hexdigest()


def teacher_specs(coord, games_per_rule):
    if games_per_rule < 8:raise ValueError("teacher_games must be >= 8")
    specs=[];used=set()
    for rule in coord.rules:
        n,k=rule['n'],rule['k']
        for i in range(games_per_rule):
            split='validation' if i < max(4,games_per_rule//5) else 'train'
            for _ in range(10000):
                # At most four moves cannot win under K >= 3; include one empty-board game.
                length=0 if i==games_per_rule-1 else int(coord.rng.choice([1,2,4]))
                cells=coord.rng.choice(n*n,size=length,replace=False)
                moves=tuple((int(a//n),int(a%n)) for a in cells)
                family=opening_key(moves,n,k)
                if family not in used and (length==0 or ((int(family[:8],16)%5==0)==(split=='validation'))):
                    used.add(family);break
            else:raise RuntimeError('cannot generate distinct teacher opening family')
            specs.append(GameSpec(
                game_id=f'teacher-{n}x{k}-{i}-{family[:12]}',n=n,k=k,
                self_version='B1',self_path=None,
                player_specs={1:{'kind':'b1','model_id':'B1','path':None},
                              2:{'kind':'b1','model_id':'B1','path':None}},
                record_players=(1,2),opponent_kind='b1',
                opening_family=f'{split}:{family}',opening_move=None,opening_moves=moves,
                seed=int(coord.rng.integers(2**31)),model_lag=0,
                search=dict(coord.cfg['search']),teacher_mode=True))
    return specs


def split_samples(samples):
    groups={'train':{},'validation':{}}
    raw={'train':0,'validation':0}
    for sample in samples:
        split=sample['opening_family'].split(':')[0]
        raw[split]+=1
        groups[split].setdefault(state_key(sample),sample)
    overlap=set(groups['train']) & set(groups['validation'])
    for key in overlap:del groups['train'][key]
    return {k:list(v.values()) for k,v in groups.items()}, {
        'raw':raw,'purged_train_overlap':len(overlap),
        'unique':{k:len(v) for k,v in groups.items()}}


def policy_batch(samples,rng,*,augment=False):
    states=[];pis=[];actions=[]
    for sample in samples:
        state=sample['state'].copy();pi=sample['pi'].copy();action=sample['action'];n=sample['n']
        if augment:
            sym=int(rng.integers(8))
            for channel in range(5):
                state[channel,:n,:n]=transform_board(state[channel,:n,:n],n,sym)
            pi=transform_mask(pi,n,sym);action=transform_action(action,n,sym)
        states.append(state);pis.append(pi);actions.append(action)
    size=len(samples)
    return {'states':np.stack(states),'pis':np.stack(pis),'actions':np.array(actions),
            'zs':np.full(size,np.nan,dtype=np.float32),
            'policy_mask':np.ones(size,dtype=bool),'value_mask':np.zeros(size,dtype=bool),
            'meta':samples}


def policy_metrics(model,samples,device):
    result={};model.eval()
    with torch.inference_mode():
        for n,k in sorted({(s['n'],s['k']) for s in samples}):
            subset=[s for s in samples if (s['n'],s['k'])==(n,k)]
            ce=top1=top3=0.;count=0
            for offset in range(0,len(subset),128):
                batch=policy_batch(subset[offset:offset+128],np.random.default_rng(0))
                x=torch.from_numpy(batch['states']).to(device)
                y=torch.from_numpy(batch['actions']).to(device)
                logits,_=model(x);logits=logits.masked_fill(~derive_mask(x),-1e9)
                ce+=torch.nn.functional.cross_entropy(logits,y,reduction='sum').item()
                top1+=(logits.argmax(1)==y).sum().item()
                top3+=(logits.topk(3,dim=1).indices==y[:,None]).any(1).sum().item()
                count+=len(y)
            result[f'{n}x{k}']={'positions':count,'ce':ce/count,'top1':top1/count,'top3':top3/count}
    return result


def run_teacher(coord,*,games_per_rule=30):
    """Collect/freeze once; restart teacher CLI to resume BC after interruption."""
    directory=coord.run_dir/'teacher-dataset';directory.mkdir(exist_ok=True)
    manifest_path=directory/'manifest.json'
    report_path=coord.run_dir/'TEACHER_REPORT.json'
    target=int(coord.cfg['learner']['warmstart_steps'])
    if target<=0:raise ValueError('teacher command requires warmstart_steps > 0')
    teacher_hash=hashlib.sha256(Path(coord.cfg['opponents']['b1_path']).read_bytes()).hexdigest()
    report=json.loads(report_path.read_text(encoding='utf8')) if report_path.exists() else {}
    try:
        coord.start_workers()
        if manifest_path.exists():
            manifest=json.loads(manifest_path.read_text(encoding='utf8'))
            if manifest['teacher_sha256']!=teacher_hash:raise ValueError('teacher changed since dataset creation')
            data={}
            for split,entry in manifest['shards'].items():
                path=directory/entry['file']
                if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:
                    raise ValueError('teacher dataset content changed')
                data[split]=read_shard(path)
        else:
            samples=[];specs=teacher_specs(coord,games_per_rule)
            completed=0
            for offset in range(0,len(specs),int(coord.cfg['run']['games_per_iteration'])):
                if coord.budget_exhausted():break
                entries,outcomes,count=coord._collect(specs[offset:offset+int(coord.cfg['run']['games_per_iteration'])])
                coord._append_games(outcomes);completed+=count
                coord.audit["total_games"] += len(outcomes)
                faults=[g for g in outcomes if g.get('fault') and not g.get('truncated')]
                if faults:raise RuntimeError(f'teacher game fault: {faults[0]}')
                for entry in entries:samples.extend(read_shard(coord.shards_dir/entry['file']))
                coord._log_event('teacher_collection',completed=completed,requested=len(specs),positions=len(samples))
            if completed!=len(specs) or coord.budget_exhausted():
                report.update(status='collection_incomplete',completed_games=completed,requested_games=len(specs))
                _atomic_write_text(report_path,json.dumps(report,indent=2));coord._finalize();return report
            data,stats=split_samples(samples)
            for rule in coord.rules:
                for split in data:
                    count=sum((s['n'],s['k'])==(rule['n'],rule['k']) for s in data[split])
                    if count<8:raise RuntimeError(f'insufficient {split} positions for rule {rule}: {count}')
            entries={k:write_shard(directory,v,name_hint=k) for k,v in data.items()}
            manifest={'schema':'gomoku-teacher-dataset/v1','teacher_sha256':teacher_hash,
                      'games_per_rule':games_per_rule,'seed':coord.cfg['run']['seed'],
                      'shards':entries,'deduplication':stats,
                      'split':'opening D4 family; train positions overlapping validation D4 families purged'}
            _atomic_write_text(manifest_path,json.dumps(manifest,indent=2))
        report.update(dataset=manifest,teacher='B1',value_head_trained=False)
        if 'before' not in report:
            report['before']=policy_metrics(coord.net,data['validation'],coord.device)
            _atomic_write_text(report_path,json.dumps(report,indent=2))
        pools={(r['n'],r['k']):[s for s in data['train'] if (s['n'],s['k'])==(r['n'],r['k'])] for r in coord.rules}
        keys=list(pools);weights=np.array([r['weight'] for r in coord.rules]);weights=weights/weights.sum()
        # Hold an exact copy: only shared trunk/policy may change, never value head parameters.
        value_before={k:v.detach().cpu().clone() for k,v in coord.net.state_dict().items() if k.startswith('value_fc')}
        while coord.learner.updates<target and not coord.budget_exhausted():
            selected=coord.rng.choice(len(keys),size=coord.cfg['learner']['batch_size'],p=weights)
            samples=[pools[keys[i]][int(coord.rng.integers(len(pools[keys[i]])))] for i in selected]
            metrics=coord.learner.warmstart_step(policy_batch(samples,coord.rng,augment=True))
            coord.audit['total_updates']+=1;coord.audit['teacher_updates']+=1
            coord.audit['total_positions']+=len(samples)
            if coord.learner.updates%25==0:
                entry=coord._checkpoint(accept=False,metrics={'teacher_progress':True});coord._publish_live(entry)
                coord._log_event('behavior_cloning',**metrics)
        unchanged=all(torch.equal(v,coord.net.state_dict()[k].detach().cpu()) for k,v in value_before.items())
        if not unchanged:raise RuntimeError('BC modified value head parameters')
        report.update(status='ready_for_selfplay' if coord.learner.updates>=target else 'bc_incomplete',
                      updates=coord.learner.updates,value_head_unchanged=unchanged,
                      after=policy_metrics(coord.net,data['validation'],coord.device))
        if report['status']=='ready_for_selfplay':
            # A recovery seed for the next RL stage, not a claimed playing-strength promotion.
            coord.next_eval_update=coord.learner.updates+int(coord.cfg['evaluation']['interval_updates'])
            entry=coord._checkpoint(accept=True,metrics={'behavior_cloning_seed':True})
            coord._publish_live(entry)
            report['seed_checkpoint']=entry['checkpoint_id']
        coord._finalize()
        report['checkpoint']=coord._last_checkpoint['checkpoint_id']
        _atomic_write_text(report_path,json.dumps(report,indent=2))
        return report
    finally:coord.shutdown()
