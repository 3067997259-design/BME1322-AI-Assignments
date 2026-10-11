import unittest, tempfile
from pathlib import Path
from unittest.mock import patch
from assignment1.training.evaluation import PairResult, result_intervals, decide, screening_trigger
from assignment1.training.config import load_config
from assignment1.training.coordinator import Coordinator

class EvaluationReviewTests(unittest.TestCase):
 def setUp(self):self.ev=load_config('assignment1/configs/training/smoke.json')['evaluation']
 def result(self, counts, scores):
  r=PairResult(rule_weights={(5,3):.2,(9,4):.3,(15,5):.5})
  for key,n,score in zip(r.rule_weights,counts,scores):
   pairs=[score]*n;r.per_rule[key]={'score':score,'pair_scores':pairs,'games':n*2};r.pair_scores.extend(pairs)
  return r
 def test_fixed_weight_not_opening_count(self):
  a=self.result([6,8,8],[1,1,0]);b=self.result([6,15,32],[1,1,0])
  self.assertEqual(a.score,.5);self.assertEqual(b.score,.5)
  self.assertEqual(result_intervals(a,self.ev)['lower'],result_intervals(b,self.ev)['lower'])
 def test_rule_regression_triggers_even_when_overall_neutral(self):
  r=self.result([6,15,32],[1,1,0])
  self.assertTrue(screening_trigger(r,None,self.ev)[0])
  decision,reason=decide(None,r,None,self.ev,has_confirm=True)
  self.assertEqual(decision,'rollback');self.assertIn('rule_upper',reason)
 def test_anchor_health_and_insufficient_pairs(self):
  r=self.result([6,15,32],[1,1,1])
  self.assertEqual(decide(None,r,PairResult(faults=1),self.ev,has_confirm=True)[0],'health_alert')
  self.assertEqual(decide(None,r,PairResult(truncated=True),self.ev,has_confirm=True)[0],'continue')
  self.assertEqual(decide(None,self.result([2,2,2],[1,1,1]),None,self.ev,has_confirm=True)[1],'insufficient_pairs')
 def test_anchor_recomputed_same_openings_and_evidence_saved(self):
  cfg=load_config('assignment1/configs/training/smoke.json')
  with tempfile.TemporaryDirectory() as td:
   c=Coordinator(cfg,run_dir=td).setup()
   try:
    with patch('assignment1.training.coordinator.run_pair_eval',side_effect=lambda *a,**kw:PairResult(wins=2,pair_scores=[1])) as run:
     c.evaluate(True);c.evaluate(False)
    self.assertEqual(run.call_count,6)
    for start in (0,3):
     left,right=run.call_args_list[start+1].kwargs,run.call_args_list[start+2].kwargs
     self.assertEqual(left['seed'],right['seed']);self.assertEqual(left['openings_per_rule'],right['openings_per_rule'])
    import json
    records=[json.loads(x) for x in (Path(td)/'events.jsonl').read_text().splitlines()]
    evidence=[x for x in records if x['kind']=='evaluation_evidence']
    self.assertEqual(len(evidence),2);self.assertIn('intervals',evidence[0]['candidate_result'])
   finally:c.shutdown()

if __name__=='__main__':unittest.main()
