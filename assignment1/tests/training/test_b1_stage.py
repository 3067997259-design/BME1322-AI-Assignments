import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from assignment1.training.b1_stage import B1Stage, b1_gate_passes, forgetting_signal
from assignment1.training.behavior_cloning import policy_batch, run_teacher, state_key
from assignment1.training.checkpoints import load_checkpoint
from assignment1.training.cli import main
from assignment1.training.config import load_config
from assignment1.training.coordinator import Coordinator, CoordinatorError
from assignment1.training.evaluation import PairResult, EvaluationStateMachine
from assignment1.training.learner import Learner, LearnerError
from assignment1.training.network import build_network
from assignment1.training.samples import read_shard, write_shard
from assignment1.tests.training.test_data import sample


class B1StageTests(unittest.TestCase):
    def test_gate_requires_every_rule_and_complete_pairs(self):
        ev={'bootstrap_resamples':200,'confidence':.95}
        r=PairResult(pair_scores=[1.]*12,rule_weights={(5,3):.2,(15,5):.8},
                     per_rule={(5,3):{'score':1.,'pair_scores':[1.]*6},
                               (15,5):{'score':1.,'pair_scores':[1.]*6}})
        change={'sufficient':True,'rules':{str(k):{'lower':0.} for k in r.rule_weights}}
        gate=lambda:b1_gate_passes(r,ev,change=change,tactics_passed=True)
        self.assertTrue(gate())
        r.per_rule[(5,3)]={'score':.5,'pair_scores':[.5]*6}
        change['rules'][str((5,3))]['lower']=-.2
        self.assertFalse(gate())  # Aggregate 90% cannot hide a small-board drop.
        change['rules'][str((5,3))]['lower']=0.
        r.per_rule[(5,3)]={'score':1.,'pair_scores':[1.]*5}
        self.assertFalse(gate())
        r.per_rule[(5,3)]={'score':1.,'pair_scores':[1.]*6}
        r.truncated=True
        self.assertFalse(gate())
        r.truncated=False;r.faults=1
        self.assertFalse(gate())

    def test_forgetting_requires_both_ce_and_top1_drop(self):
        ref={'5x3':{'ce':1.,'top1':.8}}
        self.assertEqual(forgetting_signal(ref,{'5x3':{'ce':2.,'top1':.7}}),[])
        self.assertEqual(forgetting_signal(ref,{'5x3':{'ce':1.,'top1':.4}}),[])
        self.assertEqual(forgetting_signal(ref,{'5x3':{'ce':2.,'top1':.4}}),['5x3'])

    def guard_fixture(self):
        stage=B1Stage.__new__(B1Stage)
        stage.cfg=load_config('assignment1/configs/training/smoke.json')
        stage.cfg['evaluation']['_anchor_baseline']=.8
        stage.cfg['b1_stage']={'schema':'fixed-b1/v2'}
        stage._tactics={'passed':True}
        stage.net=None;stage.teacher_data={'validation':[]};stage.device='cpu'
        stage.reference={'5x3':{'ce':1.,'top1':.8}}
        stage.stop_reason=None;stage.gate_streak=0;stage.excluded_positions=0
        stage.state_machine=EvaluationStateMachine(stage.cfg['evaluation'])
        return stage

    def test_two_complete_confirmations_stop_for_review(self):
        stage=self.guard_fixture()
        result=PairResult(pair_scores=[1.]*6,rule_weights={(5,3):1.},
                          per_rule={(5,3):{'score':1.,'pair_scores':[1.]*6,'opening_keys':list(range(6))}})
        with patch.object(stage,'_b1_comparison',return_value=(result,result)), \
             patch('assignment1.training.b1_stage.policy_metrics',return_value=stage.reference), \
             patch.object(stage,'_log_event'):
            stage.evaluate(False)
            self.assertEqual(stage.gate_streak,1);self.assertIsNone(stage.stop_reason)
            result.truncated=True;stage.evaluate(False)
            self.assertEqual(stage.gate_streak,0)
            result.truncated=False;stage.evaluate(False);stage.evaluate(False)
            self.assertEqual(stage.stop_reason,'b1_gate_ready_for_review')
            self.assertTrue(stage.budget_exhausted())

    def test_forgetting_and_b1_regression_blocks_promotion_without_fake_truncation(self):
        stage=self.guard_fixture()
        candidate=PairResult(pair_scores=[.5]*6,rule_weights={(5,3):1.},
                             per_rule={(5,3):{'score':.5,'pair_scores':[.5]*6,'opening_keys':list(range(6))}})
        anchor=PairResult(pair_scores=[1.]*6,rule_weights={(5,3):1.},
                         per_rule={(5,3):{'score':1.,'pair_scores':[1.]*6,'opening_keys':list(range(6))}})
        with patch.object(stage,'_b1_comparison',return_value=(candidate,anchor)), \
             patch('assignment1.training.b1_stage.policy_metrics',return_value={'5x3':{'ce':2.,'top1':.4}}), \
             patch.object(stage,'_log_event'),patch.object(stage,'_promote') as promote, \
             patch.object(stage,'_rollback') as rollback:
            stage._evaluate_and_apply()
            self.assertEqual(stage.stop_reason,'teacher_forgetting_and_b1_regression')
            self.assertFalse(anchor.truncated)
            promote.assert_not_called();rollback.assert_called_once()

    def test_nonfinite_loss_and_gradient_cannot_update_parameters(self):
        cfg=load_config('assignment1/configs/training/smoke.json')
        torch.set_num_threads(1)
        model=build_network(cfg['network'])
        learner=Learner(model,cfg['learner'])
        batch=policy_batch([sample()],np.random.default_rng(0))
        before={k:v.clone() for k,v in model.state_dict().items()}
        bad=copy.deepcopy(batch);bad['pis'][:]=np.nan
        with self.assertRaises(LearnerError):learner.train_step(bad)
        with self.assertRaises(LearnerError):learner.warmstart_step(bad)
        handle=next(model.parameters()).register_hook(lambda g:g*float('nan'))
        try:
            with self.assertRaises(RuntimeError):learner.train_step(batch)
        finally:handle.remove()
        self.assertEqual(learner.updates,0)
        self.assertTrue(all(torch.equal(v,model.state_dict()[k]) for k,v in before.items()))
        # Missing teacher z is allowed and must not enter value loss.
        result=learner.train_step(batch)
        self.assertEqual(result['value_positions'],0)
        self.assertTrue(np.isfinite(result['loss']))

    def test_real_bc_handoff_filter_rollback_and_resume(self):
        cfg=load_config('assignment1/configs/training/smoke.json')
        cfg['learner'].update(warmstart_steps=2,batch_size=8,device='cpu')
        cfg['resources'].update(actor_device='cpu',actor_mode='inprocess')
        cfg['run'].update(max_updates=2,max_seconds=60,games_per_iteration=8)
        cfg['evaluation']['interval_updates']=100
        with tempfile.TemporaryDirectory() as td:
            teacher=Path(td)/'teacher';run=Path(td)/'stage'
            coord=Coordinator(copy.deepcopy(cfg),run_dir=teacher).setup()
            report=run_teacher(coord,games_per_rule=14)
            self.assertEqual(report['status'],'ready_for_selfplay')
            seed=load_checkpoint(teacher/'checkpoints'/report['seed_checkpoint'])
            cfg['learner']['warmstart_steps']=0
            cfg['search'].update(opponent_mode='fixed_b1',time_limit_s=0.,tactical_checks=True)
            cfg['replay']['augment_d4']=True
            cfg['b1_stage']={'schema':'fixed-b1/v2'}
            cfg['learner']['replay_ratio']=2.
            cfg['opponents'].update(self=0.,history=0.,b1=1.)
            cfg['replay']['source_weights']={'self':0.,'matchup':.8,'teacher':.2}
            stage=B1Stage(copy.deepcopy(cfg),teacher_run=teacher,run_dir=run).setup()
            self.assertEqual(stage.learner.updates,0)
            self.assertEqual(stage.learner.optimizer.state_dict()['state'],{})
            self.assertTrue(all(torch.equal(v,stage.net.state_dict()[k]) for k,v in seed['model']['state_dict'].items()))
            self.assertFalse(stage._replay_ready())  # Teacher alone cannot start RL.
            # Reproduce a validation-equivalent state arriving from an actor.
            raw=write_shard(stage.shards_dir,[stage.teacher_data['validation'][0],stage.teacher_data['train'][0]])
            with patch.object(Coordinator,'_collect',return_value=([raw],[],1)):
                entries,_,_=stage._collect([])
            self.assertEqual(sum(e['count'] for e in entries),1)
            self.assertEqual(stage.excluded_positions,1)
            with patch.object(Coordinator,'_collect',return_value=([],[{'fault':'bad_move'}],0)):
                with self.assertRaises(CoordinatorError):stage._collect([])
            summary=stage.run()
            self.assertEqual(summary['updates'],2)
            self.assertGreater(stage.replay.source_counts()['matchup'],0)
            all_samples=[s for e in stage.replay.snapshot_index() for s in read_shard(stage.shards_dir/e['file'])]
            self.assertFalse(stage.blocked_keys & {state_key(s) for s in all_samples})
            self.assertTrue(all(s['z'] is None for s in all_samples if s['source']=='teacher'))
            self.assertTrue(all(s['z'] in (-1,0,1) for s in all_samples if s['source']=='matchup'))
            weight_only=B1Stage(copy.deepcopy(cfg),teacher_run=teacher,run_dir=Path(td)/'weight-only',
                                seed_checkpoint=stage._last_checkpoint['dir']).setup()
            self.assertEqual(weight_only.learner.updates,0)
            self.assertEqual(weight_only.learner.optimizer.state_dict()['state'],{})
            self.assertEqual(weight_only.replay.source_counts()['matchup'],0)
            self.assertTrue(all(torch.equal(v,weight_only.net.state_dict()[k]) for k,v in stage.net.state_dict().items()))
            weight_only.shutdown()
            restored=B1Stage(copy.deepcopy(cfg),teacher_run=teacher,run_dir=run,resume_from=run).setup()
            self.assertEqual(restored.learner.updates,2)
            self.assertEqual(restored.reference,stage.reference)
            self.assertEqual(restored.excluded_positions,stage.excluded_positions)
            self.assertEqual(restored._update_credit,stage._update_credit)
            restored.gate_streak=1
            restored._rollback(PairResult(pair_scores=[0.]))
            self.assertEqual(restored.learner.updates,0)
            self.assertEqual(restored.gate_streak,0)
            self.assertEqual(restored._update_credit,0.)
            self.assertEqual(restored.replay.source_counts()['matchup'],0)
            self.assertEqual(restored.replay.source_counts()['teacher'],len(restored.teacher_data['train']))
            restored.shutdown()
            with self.assertRaises(SystemExit):main(['train','--resume',str(run)])
            with self.assertRaises(SystemExit):main(['teacher','--resume',str(run)])
            provenance=json.loads((run/'B1_STAGE.json').read_text())
            provenance['seed_checkpoint']='wrong-source'
            (run/'B1_STAGE.json').write_text(json.dumps(provenance))
            with self.assertRaises(CoordinatorError):
                B1Stage(copy.deepcopy(cfg),teacher_run=teacher,run_dir=run,resume_from=run).setup()


if __name__=='__main__':unittest.main()
