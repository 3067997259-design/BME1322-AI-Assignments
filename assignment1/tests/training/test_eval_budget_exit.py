import json,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
from assignment1.training.config import load_config
from assignment1.training.coordinator import Coordinator
from assignment1.training.evaluation import run_pair_eval,decide,PairResult
class EvalBudgetTests(unittest.TestCase):
 def evaluate(self,fault):
  with patch('assignment1.training.evaluation.play_eval_game',return_value=(None,{'side':1,'error':fault})):
   return run_pair_eval(None,rules=[{'n':5,'k':3}],candidate={},opponent={},openings_per_rule=1,search_cfg={},seed=1)
 def test_budget_is_not_loss_or_fault(self):
  result=self.evaluate('eval_budget_exhausted')
  self.assertTrue(result.truncated);self.assertEqual(result.faults,0)
  self.assertEqual(result.games,0);self.assertEqual(result.pair_scores,[])
  ev=load_config('assignment1/configs/training/smoke.json')['evaluation']
  self.assertEqual(decide(None,result,None,ev,has_confirm=True)[0],'continue')
 def test_real_fault_still_health_alert(self):
  result=self.evaluate('illegal move')
  self.assertGreater(result.faults,0)
  ev=load_config('assignment1/configs/training/smoke.json')['evaluation']
  self.assertEqual(decide(None,result,None,ev,has_confirm=True)[0],'health_alert')
 def test_budget_in_confirmation_finalizes_and_restores(self):
  cfg=load_config('assignment1/configs/training/smoke.json');cfg['run'].update(max_seconds=60,max_updates=20)
  cfg['evaluation']['interval_updates']=1
  with tempfile.TemporaryDirectory() as td:
   c=Coordinator(cfg,run_dir=td).setup()
   def step():c.learner.updates=1
   def evaluate(screen=True):
    if screen:return PairResult(wins=2,pair_scores=[1.]),PairResult()
    c._started_at=time.perf_counter()-61
    return self.evaluate('eval_budget_exhausted'),PairResult(truncated=True)
   with patch.object(c,'start_workers'),patch.object(c,'_selfplay_iteration',side_effect=step),patch.object(c,'evaluate',side_effect=evaluate):
    result=c.run()
   self.assertEqual(result['updates'],1);self.assertEqual(c.next_eval_update,1)
   self.assertTrue(Path(result['last_checkpoint']['path']).is_file())
   events=[json.loads(x) for x in (Path(td)/'events.jsonl').read_text().splitlines()]
   self.assertEqual(events[-1]['kind'],'finalized');self.assertNotIn('aborted',[e['kind'] for e in events])
   restored=Coordinator(cfg,run_dir=td,resume_from=td).setup()
   try:self.assertEqual(restored.learner.updates,1);self.assertEqual(restored.next_eval_update,1)
   finally:restored.shutdown()
if __name__=='__main__':unittest.main()
