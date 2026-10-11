import copy
import json
import tempfile
import time
import unittest
from unittest.mock import patch, Mock
from pathlib import Path
import numpy as np

from assignment1.training import encoding as enc
from assignment1.training.actors import ActorContext, GameSpec, play_game
from assignment1.training.b1_policy import B1Policy
from assignment1.training.b1_evaluation import paired_change, decide_b1, tactical_check
from assignment1.training.b1_stage import B1Stage, b1_gate_passes
from assignment1.training.behavior_cloning import opening_key
from assignment1.training.config import load_config, validate_config, ConfigError
from assignment1.training.coordinator import Coordinator, CoordinatorError
from assignment1.training.evaluation import PairResult, run_pair_eval, play_eval_game
from assignment1.training.openings import development_prefixes, draw_training_prefix, family_key, is_development
from assignment1.training.puct import search
from assignment1.training.replay import ReplayBuffer
from assignment1.training.samples import make_sample
from assignment1.training.tactics import SearchDeadline


def uniform(board, player, n, k):
    return enc.legal_action_mask(board,n).astype(float), .8


def results(values):
    r=PairResult(rule_weights={(5,3):.2,(9,4):.3,(15,5):.5})
    for key,value in zip(r.rule_weights,values):
        pairs=[value]*12
        r.per_rule[key]={'score':value,'pair_scores':pairs,'opening_keys':[f'{key}-{i}' for i in range(12)]}
        r.pair_scores+=pairs
    return r


class FirstLegal:
    def __init__(self,player,n,k):pass
    def get_move(self,board,last,limit):
        cells=np.argwhere(np.asarray(board)==0)
        return tuple(map(int,cells[0]))


class StrategyFixTests(unittest.TestCase):
    def test_folded_value_stays_learning_perspective(self):
        calls=[];opponents=[];board=np.zeros((5,5),dtype=np.int8)
        def evaluate(b,p,n,k):calls.append(p);return uniform(b,p,n,k)
        def reply(b,p,n,k,last,remaining):
            opponents.append(p);return tuple(map(int,np.argwhere(b==0)[0]))
        r=search(board,1,5,3,evaluate,simulations=1,opponent_reply=reply,rng=np.random.default_rng(0))
        self.assertEqual(calls,[1,1]);self.assertEqual(opponents,[2])
        self.assertAlmostEqual(r.root_value,.8);self.assertEqual(int(r.visits.sum()),1)
        self.assertTrue(np.all(board==0))

    def test_folded_actual_opponent_win_is_negative_without_network(self):
        board=np.zeros((5,5),dtype=np.int8);board[0,:2]=2;calls=[]
        def evaluate(b,p,n,k):
            calls.append(p);priors=np.zeros(225);priors[64]=1.;return priors,.8
        r=search(board,1,5,3,evaluate,simulations=1,tactical_checks=False,
                 opponent_reply=lambda *args:(0,2))
        self.assertEqual(calls,[1]);self.assertEqual(r.root_value,-1.)

    def test_folded_own_win_does_not_call_opponent(self):
        board=np.zeros((5,5),dtype=np.int8);board[0,:2]=1
        def reply(*args):raise AssertionError('reply after terminal win')
        r=search(board,1,5,3,uniform,simulations=3,opponent_reply=reply)
        self.assertEqual(r.action,2);self.assertEqual(r.root_value,1.)
        self.assertEqual(r.visits[2],3);self.assertEqual(r.pi[2],1.)

    def test_cancelled_folded_simulation_has_no_label_or_visit(self):
        def reply(*args):raise SearchDeadline()
        r=search(np.zeros((5,5),dtype=np.int8),1,5,3,uniform,simulations=3,opponent_reply=reply)
        self.assertEqual(int(r.visits.sum()),0);self.assertIsNone(r.pi);self.assertFalse(r.complete)

    def test_illegal_folded_reply_rejected_and_board_not_mutated(self):
        board=np.zeros((5,5),dtype=np.int8)
        for bad in [(True,1),(20,0),(-1,0),'bad']:
            with self.subTest(reply=bad),self.assertRaises(ValueError):
                search(board,1,5,3,uniform,simulations=1,opponent_reply=lambda *args:bad)
        self.assertFalse(board.any())

    def test_tactics_ignore_hostile_priors_with_real_visits(self):
        def hostile(b,p,n,k):
            priors=enc.legal_action_mask(b,n).astype(float);priors[2]=0.;return priors,-.9
        rules=[{'n':5,'k':3},{'n':9,'k':4},{'n':15,'k':5}]
        probes=tactical_check(hostile,rules)
        self.assertTrue(probes['passed']);self.assertEqual(len(probes['cases']),6)
        self.assertTrue(all(x['visits']==2 for x in probes['cases']))

    def test_b1_response_cache_respects_budget_and_last_move(self):
        policy=B1Policy(FirstLegal,.1);board=np.zeros((5,5),dtype=np.int8)
        with self.assertRaises(SearchDeadline):policy(board,1,5,3,None,.01)
        self.assertEqual(policy.calls,0)
        self.assertEqual(policy(board,1,5,3,(2,2)),(0,0))
        policy(board,1,5,3,(2,2),.001)
        self.assertEqual(policy.hits,1)
        policy(board,1,5,3,(2,3));self.assertEqual(policy.calls,2)

    def test_prefix_partition_and_d4_uniqueness(self):
        rng=np.random.default_rng(0)
        for n,k in [(5,3),(9,4),(15,5)]:
            dev=development_prefixes(n,k,32,0)
            keys={family_key(m,n,k) for m in dev};self.assertEqual(len(keys),32)
            for prefix in dev:self.assertTrue(is_development(prefix,n,k))
            for _ in range(80):
                prefix,key=draw_training_prefix(n,k,rng)
                self.assertEqual(key,opening_key(prefix,n,k))
                self.assertFalse(is_development(prefix,n,k));self.assertNotIn(key,keys)

    def test_evaluation_keeps_complete_unique_paired_prefixes(self):
        with patch('assignment1.training.evaluation.play_eval_game',return_value=(1,None)) as play:
            result=run_pair_eval(None,rules=[{'n':5,'k':3}],candidate={'kind':'net'},
                                 opponent={'kind':'b1'},openings_per_rule=12,
                                 search_cfg={},seed=0,multi_prefix=True)
        self.assertEqual(result.games,24);self.assertEqual(result.score,.5)
        info=result.per_rule[(5,3)];self.assertEqual(len(set(info['opening_keys'])),12)
        for i in range(12):
            first=play.call_args_list[2*i];second=play.call_args_list[2*i+1]
            self.assertEqual(first.kwargs['opening_moves'],second.kwargs['opening_moves'])
            self.assertIsNone(first.args[5])

    def test_evaluation_budget_cancellation_is_not_a_fault_or_played_loss(self):
        class Registry:
            def load(self,*args,**kwargs):pass
        class Context:
            registry=Registry();b1_class=FirstLegal;b1_time_limit_s=.1
            def b1_reply(self,*args):raise SearchDeadline()
        winner,fault=play_eval_game(Context(),5,3,{'kind':'b1'},{'kind':'net'},
                                   None,0,{'opponent_mode':'fixed_b1'})
        self.assertIsNone(winner);self.assertEqual(fault['error'],'eval_budget_exhausted')
        with patch('assignment1.training.evaluation.play_eval_game',return_value=(winner,fault)):
            result=run_pair_eval(None,rules=[{'n':5,'k':3}],candidate={'kind':'net'},opponent={'kind':'b1'},
                                 openings_per_rule=6,search_cfg={},seed=0,multi_prefix=True)
        self.assertTrue(result.truncated);self.assertEqual(result.games,0);self.assertEqual(result.faults,0)

    def test_late_winning_move_is_cancelled_in_sampling_and_evaluation(self):
        def slow(b,p,n,k):time.sleep(.03);return uniform(b,p,n,k)
        class Registry:
            def load(self,*args,**kwargs):pass
        class Context:
            registry=Registry();b1_class=FirstLegal;b1_time_limit_s=.1;search={'simulations':2}
            def adapter(self,model):return slow
        players={1:{'kind':'self','model_id':'frozen'},2:{'kind':'b1','model_id':'B1'}}
        opening=((0,0),(4,4),(0,1),(4,3))
        spec=GameSpec('late',5,3,'frozen',None,players,(1,),'b1','train:x',None,0,0,
                      search={'simulations':2},opening_moves=opening)
        samples,outcome=play_game(Context(),spec,np.random.default_rng(0),deadline=time.perf_counter()+.01)
        self.assertEqual(samples,[]);self.assertTrue(outcome['truncated'])
        winner,fault=play_eval_game(Context(),5,3,players[1],players[2],None,0,{'simulations':2},
                                   deadline=time.perf_counter()+.01,opening_moves=opening)
        self.assertIsNone(winner);self.assertEqual(fault['error'],'eval_budget_exhausted')

    def test_d4_replay_targets_align_and_original_shards_unchanged(self):
        board=np.zeros((5,5),dtype=np.int8);board[0,0]=1;board[2,1]=2
        action=3;pi=np.zeros(225,dtype=np.float32);pi[action]=1.
        s=make_sample(n=5,k=3,game_id='g',opening_family='train:x',ply=3,current_player=1,
                      state=enc.encode(board,1,5,3),mask=enc.legal_action_mask(board,5),action=action,
                      pi=pi,z=-1.,policy_target_kind='search_pi',source='matchup',
                      self_version='frozen',opp_version='B1',search={},seed=0)
        with tempfile.TemporaryDirectory() as td:
            buf=ReplayBuffer(100,augment_d4=True)
            entry=buf.save_and_add(td,[s],checkpoint_id='c');path=Path(td)/entry['file'];before=path.read_bytes()
            batch=buf.sample_batch(100,np.random.default_rng(0))
            self.assertEqual(len({m['augmentation_symmetry'] for m in batch['meta']}),8)
            for i,m in enumerate(batch['meta']):
                sym=m['augmentation_symmetry'];expected=enc.encode(enc.transform_board(board,5,sym),1,5,3)
                np.testing.assert_allclose(batch['states'][i],expected,atol=.001)
                target=enc.transform_action(action,5,sym)
                self.assertEqual(batch['actions'][i],target);self.assertEqual(batch['pis'][i,target],1.)
                self.assertEqual(batch['zs'][i],-1.)
            self.assertEqual(path.read_bytes(),before)

    def test_paired_selection_cannot_hide_rule_regression(self):
        ev={'bootstrap_resamples':200,'confidence':.95}
        old=results([.75,.25,.25]);new=results([.5,1.,1.])
        decision,reason,change=decide_b1(new,old,ev,{},tactics_passed=True)
        self.assertEqual(decision,'rollback');self.assertIn('5, 3',reason)
        good=results([.75,.5,.5]);self.assertEqual(decide_b1(good,old,ev,{},tactics_passed=True)[0],'promote')
        self.assertEqual(decide_b1(good,old,ev,{},tactics_passed=False)[0],'continue')
        good.truncated=True;self.assertEqual(decide_b1(good,old,ev,{},tactics_passed=True)[0],'continue')

    def test_paired_keys_and_weights_must_match(self):
        ev={'bootstrap_resamples':200,'confidence':.95};old=results([.5]*3);new=copy.deepcopy(old)
        new.per_rule[(5,3)]['opening_keys'].reverse()
        with self.assertRaises(ValueError):paired_change(new,old,ev)
        self.assertEqual(decide_b1(new,old,ev,{},tactics_passed=True)[0],'health_alert')

    def test_gate_accepts_small_board_stability_but_requires_large_advantage(self):
        ev={'bootstrap_resamples':200,'confidence':.95};old=results([.5,.5,.5]);new=results([.5,1.,1.])
        change=paired_change(new,old,ev)
        self.assertTrue(b1_gate_passes(new,ev,change=change,tactics_passed=True))
        new.per_rule[(15,5)]['pair_scores']=[.5]*12
        self.assertFalse(b1_gate_passes(new,ev,change=change,tactics_passed=True))

    def test_advice_only_on_complete_learning_games_and_never_value_targets(self):
        cfg={'simulations':2,'opponent_mode':'fixed_b1','teacher_advice_probability':1.,'teacher_advice_max':3}
        class Context:
            b1_class=FirstLegal;b1_time_limit_s=.1;search=cfg
            def adapter(self,model):return uniform
            def b1_reply(self,b,p,n,k,last=None,remaining=None):return tuple(map(int,np.argwhere(b==0)[0]))
        spec=GameSpec('g',5,3,'frozen',None,{1:{'kind':'self','model_id':'frozen'},2:{'kind':'b1','model_id':'B1'}},
                      (1,),'b1','train:x',None,0,0,search=cfg)
        samples,outcome=play_game(Context(),spec,np.random.default_rng(0))
        self.assertIsNone(outcome['fault']);advice=[s for s in samples if s['source']=='teacher']
        self.assertTrue(advice);self.assertLessEqual(len(advice),3)
        self.assertTrue(all(s['z'] is None and s['current_player']==1 for s in advice))
        self.assertTrue(all(s['search']['value_semantics']=='fixed_b1/v2' for s in samples if s['source']=='matchup'))
        samples,outcome=play_game(Context(),spec,np.random.default_rng(0),deadline=time.perf_counter()-1)
        self.assertEqual(samples,[]);self.assertTrue(outcome['truncated'])

    def test_legacy_resume_rejected_before_any_writes(self):
        cfg=load_config('assignment1/configs/training/b1-opponent-stage-v2.json')
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'B1_STAGE.json';p.write_text('{}')
            before=p.read_bytes()
            with self.assertRaisesRegex(CoordinatorError,'legacy'):
                B1Stage(cfg,teacher_run='absent',run_dir=td,resume_from=td)
            self.assertEqual(p.read_bytes(),before)

    def test_config_rejects_unversioned_fixed_opponent_and_nonfinite_ratio(self):
        cfg=load_config('assignment1/configs/training/b1-opponent-stage-v2.json')
        cfg.pop('_source',None);bad=copy.deepcopy(cfg);bad.pop('b1_stage')
        with self.assertRaises(ConfigError):validate_config(bad)
        cfg['learner']['replay_ratio']=float('nan')
        with self.assertRaises(ConfigError):validate_config(cfg)

    def test_versioned_b1_config_cannot_bypass_guards(self):
        cfg=load_config('assignment1/configs/training/b1-opponent-stage-v2.json')
        with self.assertRaisesRegex(CoordinatorError,'b1-stage'):Coordinator(cfg)

    def test_replay_ratio_carries_fractional_actor_batches(self):
        stage=Coordinator.__new__(Coordinator)
        stage.cfg={'run':{'games_per_iteration':1,'prints_every':100},
                   'learner':{'batch_size':4,'replay_ratio':2.},'replay':{}}
        stage._update_credit=0.;stage.live={'checkpoint_id':'frozen'}
        stage.shards_dir=Path('unused');stage.rng=np.random.default_rng(0)
        stage.audit={'total_games':0,'truncated_games':0,'total_simulations':0,
                     'total_updates':0,'total_positions':0}
        stage.replay=Mock(total_positions=3)
        stage.replay.sample_batch.return_value={'states':np.zeros((4,5,15,15))}
        stage.learner=Mock(updates=0)
        def count_only(batch):stage.learner.updates+=1;return {}
        stage.learner.train_step.side_effect=count_only
        for name in ('_ensure_live_snapshot','_make_game_spec','_append_games','_log_event','_enforce_version_lag'):
            setattr(stage,name,Mock())
        stage._replay_ready=lambda:True;stage.budget_exhausted=lambda:False
        stage._collect=lambda specs:([{'file':'test','count':3}],[],1)
        for _ in range(3):stage._selfplay_iteration()
        self.assertEqual(stage.learner.updates,4)
        self.assertEqual(stage.audit['total_positions'],16)
        self.assertAlmostEqual(stage._update_credit,.5)


if __name__=='__main__':unittest.main()
