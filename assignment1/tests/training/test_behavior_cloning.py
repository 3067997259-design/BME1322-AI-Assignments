import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from assignment1.training.behavior_cloning import state_key,split_samples,policy_batch,teacher_specs,run_teacher
from assignment1.training.config import load_config
from assignment1.training.coordinator import Coordinator
from assignment1.tests.training.test_data import sample

class BehaviorCloningTests(unittest.TestCase):
 def sample(self):
  s=sample();s['opening_family']='train:family';s['state'][0,1,2]=1
  s['action']=3;s['pi']=np.eye(225,dtype=np.float32)[3]
  s['source']='teacher';s['z']=None;s['policy_target_kind']='teacher_action';s['teacher_id']='B1'
  return s
 def test_d4_targets_and_validation_overlap(self):
  a=self.sample();batch=policy_batch([a],np.random.default_rng(2),augment=True)
  b=copy.deepcopy(a);b['state']=batch['states'][0];b['action']=int(batch['actions'][0]);b['pi']=batch['pis'][0];b['opening_family']='validation:other'
  self.assertEqual(state_key(a),state_key(b));self.assertEqual(b['pi'][b['action']],1.)
  self.assertFalse(batch['value_mask'].any());self.assertTrue(np.isnan(batch['zs']).all())
  data,stats=split_samples([a,b]);self.assertEqual(len(data['train']),0);self.assertEqual(stats['purged_train_overlap'],1)
 def test_teacher_dataset_clone_resume_and_selfplay(self):
  cfg=load_config('assignment1/configs/training/smoke.json')
  cfg['learner'].update(warmstart_steps=4,batch_size=8,device='cpu')
  cfg['run'].update(max_updates=2,max_seconds=60,games_per_iteration=8)
  cfg['evaluation']['interval_updates']=100
  cfg['replay']['source_weights']={'self':1.0,'teacher':0.0}
  with tempfile.TemporaryDirectory() as td:
   coord=Coordinator(cfg,run_dir=td).setup()
   original={k:v.clone() for k,v in coord.net.state_dict().items() if k.startswith('value_fc')}
   specs=teacher_specs(coord,14)
   self.assertTrue(all(s.teacher_mode and len(s.opening_moves) in (0,1,2,4) for s in specs))
   report=run_teacher(coord,games_per_rule=14)
   self.assertEqual(report['status'],'bc_incomplete')
   manifest=(Path(td)/'teacher-dataset/manifest.json').read_bytes()
   cfg['run']['max_updates']=4
   coord=Coordinator(cfg,run_dir=td,resume_from=td).setup()
   report=run_teacher(coord,games_per_rule=14)
   self.assertEqual((Path(td)/'teacher-dataset/manifest.json').read_bytes(),manifest)
   self.assertEqual(report['status'],'ready_for_selfplay');self.assertTrue(report['value_head_unchanged'])
   self.assertTrue(all(torch.equal(v,coord.net.state_dict()[k]) for k,v in original.items()))
   self.assertEqual(coord.next_eval_update,104)
   # Frozen validation is never added to replay; the next update is ordinary self-play.
   cfg['run']['max_updates']=5
   resumed=Coordinator(cfg,run_dir=td,resume_from=td)
   result=resumed.run()
   self.assertEqual(result['updates'],5);self.assertEqual(result['audit']['teacher_updates'],4)
   self.assertGreater(result['positions'],0)
   self.assertEqual(resumed.replay.source_counts()['teacher'],0)

if __name__=='__main__':unittest.main()
