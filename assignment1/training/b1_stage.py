"""Bounded B1-only RL from a frozen BC seed, with teacher/validation guards."""
import hashlib
import json
from pathlib import Path
from .coordinator import Coordinator, CoordinatorError
import numpy as np
from .checkpoints import load_checkpoint, _atomic_write_text
from .behavior_cloning import policy_metrics, state_key
from .evaluation import result_intervals, run_pair_eval, PROMOTE, ROLLBACK, HEALTH_ALERT
from .b1_evaluation import decide_b1, tactical_check
from .openings import draw_training_prefix
from .samples import read_shard, write_shard


SEMANTICS = 'fixed-b1/v2'


def b1_gate_passes(result, ev, *, change=None, tactics_passed=False, stage_cfg=None):
    if result.faults or result.truncated:return False
    ci=result_intervals(result,ev)
    stage_cfg = stage_cfg or {}
    if not (ci['sufficient'] and ci['rules'] and tactics_passed
            and change and change['sufficient']):return False
    for key, info in result.per_rule.items():
        rule_ci = ci['rules'][str(key)]
        if key == (5,3):
            # A paired 50% on the strongly first-player-favoured teaching board
            # is a stability check, not a demand for an impossible >55% gate.
            if (info['score'] < stage_cfg.get('small_board_floor',.45)
                    or change['rules'][str(key)]['lower'] < -stage_cfg.get('rule_regression_margin',.05)):
                return False
        elif rule_ci['lower'] <= .55:return False
    return True


def forgetting_signal(reference,current):
    return [key for key,r in reference.items() if key in current
            and current[key]['ce']>1.5*r['ce']+.25
            and current[key]['top1']<r['top1']-.20]


class B1Stage(Coordinator):
    b1_semantics = SEMANTICS
    def __init__(self,cfg,*,teacher_run,run_dir=None,resume_from=None,seed_checkpoint=None):
        if (cfg.get('b1_stage',{}).get('schema') != SEMANTICS
                or cfg['search'].get('opponent_mode') != 'fixed_b1'
                or not cfg['search'].get('tactical_checks',True)
                or not cfg['replay'].get('augment_d4')):
            raise CoordinatorError('B1 stage requires fixed-b1/v2 config; legacy runs are frozen')
        if resume_from and seed_checkpoint:
            raise CoordinatorError('weight-only seed and full-state resume are mutually exclusive')
        destination = Path(run_dir or Path(cfg['run']['runs_dir']) / cfg['run']['name'])
        if resume_from:
            provenance = json.loads((destination/'B1_STAGE.json').read_text(encoding='utf8'))
            if provenance.get('schema') != SEMANTICS:
                raise CoordinatorError('legacy B1 replay/optimizer cannot resume under v2 semantics; use a new run and weight-only seed')
            seed_checkpoint = provenance['seed_checkpoint']
        elif destination.exists() and any(destination.iterdir()):
            raise CoordinatorError('new B1 stage requires an empty output directory')
        self.teacher_run=Path(teacher_run).resolve()
        self.source_manifest=json.loads((self.teacher_run/'teacher-dataset/manifest.json').read_text(encoding='utf8'))
        report=json.loads((self.teacher_run/'TEACHER_REPORT.json').read_text(encoding='utf8'))
        if report.get('status')!='ready_for_selfplay':raise CoordinatorError('BC stage incomplete')
        self.bc_seed_dir=self.teacher_run/'checkpoints'/report['seed_checkpoint']
        self.seed_dir=Path(seed_checkpoint).resolve() if seed_checkpoint else self.bc_seed_dir
        self.teacher_data={}
        for split,entry in self.source_manifest['shards'].items():
            path=self.teacher_run/'teacher-dataset'/entry['file']
            if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:
                raise CoordinatorError('teacher dataset hash changed')
            self.teacher_data[split]=read_shard(path)
        if hashlib.sha256(Path(cfg['opponents']['b1_path']).read_bytes()).hexdigest()!=self.source_manifest['teacher_sha256']:
            raise CoordinatorError('B1 changed since BC dataset creation')
        self.blocked_keys={state_key(s) for s in self.teacher_data['validation']}
        self.blocked_openings={s['opening_family'].split(':')[-1] for s in self.teacher_data['validation']}
        if self.blocked_keys & {state_key(s) for s in self.teacher_data['train']}:
            raise CoordinatorError('teacher train/validation overlap')
        if cfg['opponents']['b1']!=1 or cfg['opponents']['self'] or cfg['opponents']['history']:
            raise CoordinatorError('B1 stage requires B1-only opponents')
        if cfg['learner']['warmstart_steps']:
            raise CoordinatorError('BC is already complete; B1 stage warmstart_steps must be zero')
        weights=cfg['replay'].get('source_weights',{})
        if weights.get('teacher',0)<=0 or weights.get('matchup',0)<=0 or weights.get('self',0):
            raise CoordinatorError('B1 stage requires teacher and matchup replay weights only')
        expected={(r['n'],r['k']) for r in cfg['rules']['resolved']}
        for samples in self.teacher_data.values():
            if {(s['n'],s['k']) for s in samples}!=expected:
                raise CoordinatorError('B1 stage rules differ from teacher coverage')
        if cfg['replay']['capacity_positions']<len(self.teacher_data['train'])+cfg['learner']['batch_size']:
            raise CoordinatorError('replay capacity cannot hold teacher protection set')
        self.teacher_entry=None;self.reference={};self.stop_reason=None;self.gate_streak=0
        self.last_b1={};self.excluded_positions=0
        super().__init__(cfg,run_dir=run_dir,resume_from=resume_from)

    def _ensure_teacher(self):
        if self.teacher_entry is None or not (self.shards_dir/self.teacher_entry['file']).exists():
            self.teacher_entry=write_shard(self.shards_dir,self.teacher_data['train'],name_hint='protected-teacher')
        self.replay.add_shard(self.shards_dir/self.teacher_entry['file'],self.teacher_entry,
                              checkpoint_id='frozen-teacher')

    def _publish_initial(self):
        seed=load_checkpoint(self.seed_dir)
        if self.seed_dir == self.bc_seed_dir and seed['state'].get('replay_index'):
            raise CoordinatorError('expected pure BC seed without RL replay')
        self.net.load_state_dict(seed['model']['state_dict'])
        self.reference=policy_metrics(self.net,self.teacher_data['validation'],self.device)
        self._ensure_teacher()
        _atomic_write_text(self.run_dir/'B1_STAGE.json',json.dumps({
            'schema':SEMANTICS,
            'teacher_run':str(self.teacher_run),'seed_checkpoint':str(self.seed_dir),
            'seed_model_sha256':seed['meta']['model_sha256'],
            'dataset':self.source_manifest,'reference':self.reference,
            'optimizer':'weight-only initialization; new Adam and stage update zero; no legacy RL replay or RNG',
            'value_semantics':'learning-player return against the fixed B1 controller; network evaluated only on learning-player turns',
            'gate':'two complete batches; 5x3 stability+tactics, other rules B1 lower >0.55; stop for manual review'
        },indent=2))
        # Include the protected teacher set in the recovery seed's replay index.
        entry=self._checkpoint(accept=True,metrics={'behavior_cloning_seed':True})
        self._log_event('initial_checkpoint',checkpoint_id=entry['checkpoint_id'])
        return entry

    def _extra_state(self):
        state=super()._extra_state()
        state['b1_stage']={'schema':SEMANTICS,'reference':self.reference,'stop_reason':self.stop_reason,
                           'gate_streak':self.gate_streak,'excluded_positions':self.excluded_positions,
                           'last_b1':self.last_b1}
        return state

    def _resume(self):
        provenance=json.loads((self.run_dir/'B1_STAGE.json').read_text(encoding='utf8'))
        try:
            seed=load_checkpoint(self.seed_dir)
        except Exception as exc:
            raise CoordinatorError('B1 stage seed provenance unavailable') from exc
        if seed['meta']['model_sha256'] != provenance['seed_model_sha256']:
            raise CoordinatorError('B1 stage seed model changed')
        if (Path(provenance['teacher_run']).resolve()!=self.teacher_run
                or provenance['dataset']!=self.source_manifest
                or Path(provenance['seed_checkpoint']).resolve()!=self.seed_dir):
            raise CoordinatorError('B1 stage teacher provenance changed; refusing resume')
        super()._resume()
        data=load_checkpoint(self._last_checkpoint['path'])['state']['extra'].get('b1_stage')
        if not data or data.get('schema')!=SEMANTICS:
            raise CoordinatorError('checkpoint does not use fixed-b1/v2 value semantics')
        self.reference=data['reference'];self.stop_reason=data['stop_reason']
        self.gate_streak=data['gate_streak'];self.excluded_positions=data['excluded_positions']
        self.last_b1=data['last_b1']
        self._ensure_teacher()

    def _replay_ready(self):
        self._ensure_teacher()
        return self.replay.source_counts().get('matchup',0)>0 and super()._replay_ready()

    def _make_game_spec(self,index):
        spec=super()._make_game_spec(index)
        moves,key=draw_training_prefix(spec.n,spec.k,self.rng,self.blocked_openings)
        spec.opening_moves=moves;spec.opening_family=f'train:{key}'
        return spec

    def _b1_comparison(self,screen):
        ctx=self._eval_context();deadline=self._remaining_deadline()
        candidate=self._register_candidate()
        accepted={'kind':'net','model_id':f"accepted-{self.accepted['checkpoint_id']}",
                  'path':self.accepted['path']}
        self.eval_registry.load(accepted['path'],model_id=accepted['model_id'])
        ev=self.cfg['evaluation'];count=ev['screen_openings'] if screen else ev['confirm_openings']
        seed=int(self.rng.integers(2**31));search_cfg=self._eval_search_cfg()
        kwargs=dict(rules=self._eval_rules(),opponent={'kind':'b1','model_id':'B1','path':None},
                    openings_per_rule=count,search_cfg=search_cfg,seed=seed,deadline=deadline,
                    multi_prefix=True)
        current=run_pair_eval(ctx,candidate=candidate,**kwargs)
        baseline=run_pair_eval(ctx,candidate=accepted,**kwargs)
        probes=tactical_check(ctx.adapter(candidate['model_id']),self._eval_rules(),deadline=deadline)
        self.audit['total_eval_games']+=current.games+baseline.games
        def evidence(result):
            return {'score':result.score,'per_rule':{str(k):v for k,v in result.per_rule.items()},
                    'faults':result.faults,'fault_details':result.fault_details,
                    'truncated':result.truncated,'elapsed_s':result.elapsed_s,
                    'intervals':result_intervals(result,ev),'color_detail':result.color_detail}
        self._log_event('evaluation_evidence',phase='screen' if screen else 'confirm',
                        schema=SEMANTICS,seed=seed,update=self.learner.updates,
                        candidate_b1=evidence(current),accepted_b1=evidence(baseline),tactics=probes)
        self._tactics=probes
        return current,baseline

    def _collect(self,specs):
        entries,outcomes,completed=super()._collect(specs)
        faults=[o for o in outcomes if o.get('fault') and not o.get('truncated')]
        if faults:raise CoordinatorError(f'B1 stage sampling fault: {faults[0]}')
        filtered=[]
        for entry in entries:
            raw=read_shard(self.shards_dir/entry['file'])
            kept=[s for s in raw if state_key(s) not in self.blocked_keys]
            self.excluded_positions+=len(raw)-len(kept)
            if kept:filtered.append(write_shard(self.shards_dir,kept,name_hint='guarded-matchup'))
        return filtered,outcomes,completed

    def evaluate(self,screen=True):
        candidate,baseline=self._b1_comparison(screen)
        decision,reason,change=decide_b1(candidate,baseline,self.cfg['evaluation'],
                                       self.cfg['b1_stage'],tactics_passed=self._tactics['passed'])
        self._b1_decision=(decision,reason,change)
        metrics=policy_metrics(self.net,self.teacher_data['validation'],self.device)
        forgotten=forgetting_signal(self.reference,metrics)
        healthy=(not candidate.faults and not candidate.truncated
                 and not baseline.faults and not baseline.truncated)
        regression=decision==ROLLBACK
        self.last_b1={'score':candidate.score,'accepted_score':baseline.score,
                     'per_rule':{str(k):v for k,v in candidate.per_rule.items()},
                     'intervals':result_intervals(candidate,self.cfg['evaluation']),
                     'paired_change':change,'tactics':self._tactics,
                     'faults':candidate.faults+baseline.faults,
                     'truncated':candidate.truncated or baseline.truncated}
        if forgotten and regression and not screen:
            self.stop_reason='teacher_forgetting_and_b1_regression'
        if not screen and healthy:
            passed=b1_gate_passes(candidate,self.cfg['evaluation'],change=change,
                                  tactics_passed=self._tactics['passed'],stage_cfg=self.cfg['b1_stage'])
            self.gate_streak=self.gate_streak+1 if passed else 0
            if self.gate_streak>=2 and not self.stop_reason:self.stop_reason='b1_gate_ready_for_review'
        elif not screen:self.gate_streak=0
        self._log_event('b1_stage_guard',phase='screen' if screen else 'confirm',
                        teacher_validation=metrics,forgotten_rules=forgotten,
                        b1=self.last_b1,gate_streak=self.gate_streak,stop_reason=self.stop_reason,
                        excluded_validation_positions=self.excluded_positions)
        return candidate,baseline

    def _evaluate_and_apply(self):
        # Always perform confirmation: a stable B1 win must not depend on beating
        # the previous network enough to trigger the ordinary screening phase.
        result,anchor=self.evaluate(screen=False)
        decision,reason,_=self._b1_decision
        if decision==HEALTH_ALERT:
            raise CoordinatorError(f'B1 stage evaluation fault: {result.fault_details + anchor.fault_details}')
        self._log_event('confirm_decision',decision=decision,reason=reason)
        if decision==PROMOTE:
            self.state_machine.consecutive_rollbacks=0
            self._promote(result)
        elif decision==ROLLBACK:
            self.state_machine.consecutive_rollbacks+=1
            self._rollback(result)

    def _rollback(self,result):
        self.gate_streak=0
        # A candidate failing the ordinary regression gate is not ready to graduate.
        if self.stop_reason=='b1_gate_ready_for_review':self.stop_reason=None
        super()._rollback(result)
        self._ensure_teacher()

    def budget_exhausted(self):
        return bool(self.stop_reason) or super().budget_exhausted()

    def summary(self):
        result=super().summary()
        result['b1_stage']={'teacher_seed':str(self.seed_dir),'stop_reason':self.stop_reason,
                            'gate_streak':self.gate_streak,'last_b1':self.last_b1,
                            'excluded_validation_positions':self.excluded_positions}
        return result
