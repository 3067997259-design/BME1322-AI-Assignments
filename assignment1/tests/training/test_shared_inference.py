"""Shared inference: real spawn process, numerical parity and bounded failures."""
import copy
import queue
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from assignment1.training.config import load_config, ConfigError, validate_config
from assignment1.training.network import build_network
from assignment1.training.evaluator import Evaluator, ModelRegistry
from assignment1.training.inference_server import InferenceServer, RemoteEvaluator, RemoteRegistry
from assignment1.training.coordinator import Coordinator
from assignment1.training.evaluation import (build_eval_games, make_openings,
                                             PairResult, run_pair_eval)
from assignment1.tests.training.test_data import sample


class SharedInferenceTests(unittest.TestCase):
    def model_file(self, directory, name, seed):
        torch.manual_seed(seed)
        model=build_network({"channels":16,"blocks":1,"groups":4,"value_hidden":32})
        path=Path(directory)/name
        torch.save({"arch":model.arch_config(),"state_dict":model.state_dict()},path)
        return path

    def test_real_batch_and_model_isolation(self):
        self.check_real_batch("cpu", False)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_graph_batch_and_model_isolation(self):
        self.check_real_batch("cuda", True)
        from assignment1.training.inference_server import GraphForward
        model=build_network({"channels":16,"blocks":1,"groups":4,"value_hidden":32}).cuda().eval()
        graph=GraphForward(model,4)
        with torch.inference_mode():
            for count in (3,1,4):
                states=np.random.default_rng(count).normal(size=(count,5,15,15)).astype(np.float32)
                states[:,2]=1
                actual=graph(states)
                expected=model(torch.from_numpy(states).cuda())
                for left,right in zip(actual,expected):
                    np.testing.assert_allclose(left,right.cpu().numpy(),rtol=1e-4,atol=1e-6)

    def check_real_batch(self, device, graphs):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as td:
            paths=[self.model_file(td,"a.pt",1),self.model_file(td,"b.pt",2)]
            server=InferenceServer(4,device=device,batch=4,wait_ms=40,cuda_graphs=graphs)
            try:
                clients=[]
                for i in range(4):
                    registry=RemoteRegistry()
                    registry.load(paths[i//2],model_id=f"alias-{i}")
                    clients.append(RemoteEvaluator(registry,server.endpoint(i)))
                barrier=threading.Barrier(4)
                board=np.zeros((5,5),dtype=np.int8)
                def call(i):
                    barrier.wait()
                    return clients[i].evaluate_state(board,1,5,3,f"alias-{i}")
                with ThreadPoolExecutor(4) as executor:
                    remote=list(executor.map(call,range(4)))
                local_reg=ModelRegistry();local=Evaluator(local_reg)
                for i in range(4):
                    local_reg.load(paths[i//2],model_id=f"alias-{i}")
                    direct=local.evaluate_state(board,1,5,3,f"alias-{i}")
                    np.testing.assert_allclose(remote[i][0],direct[0],rtol=1e-5,atol=1e-7)
                    self.assertAlmostEqual(remote[i][1],direct[1],places=5)
                self.assertFalse(np.allclose(remote[0][0],remote[2][0]))
                stats=server.snapshot()
                self.assertEqual(stats["states"],4)
                self.assertGreaterEqual(stats["max_batch"],2)
                self.assertEqual(stats["errors"],0)
                self.assertTrue(server.proc.is_alive())
            finally:server.shutdown()
            self.assertFalse(server.proc.is_alive())

    def test_missing_service_is_bounded_and_late_reply_ignored(self):
        registry=RemoteRegistry();registry.paths["test"]="fixture-immutable.pt"
        req,resp=queue.Queue(1),queue.Queue()
        evaluator=RemoteEvaluator(registry,(req,resp,0,.03))
        board=np.zeros((5,5),dtype=np.int8)
        start=time.perf_counter()
        with self.assertRaises(TimeoutError):
            evaluator.evaluate_state(board,1,5,3,"test")
        self.assertLess(time.perf_counter()-start,.3)
        req.get()
        # A late result from request 1 must not satisfy request 2.
        resp.put({"id":(0,1),"ok":True,"logits":np.zeros(225),"value":1.})
        with self.assertRaises(TimeoutError):
            evaluator.evaluate_state(board,1,5,3,"test")

    def test_shared_requires_process_actors(self):
        raw=load_config("assignment1/configs/training/smoke.json")
        raw.pop("_source",None);raw["rules"].pop("resolved",None)
        raw["resources"]["inference_mode"]="shared"
        with self.assertRaises(ConfigError):validate_config(raw)

    def test_real_coordinator_shared_collection(self):
        cfg=load_config("assignment1/configs/training/smoke-process.json")
        cfg["learner"].update(device="cpu",torch_threads=1,batch_size=4)
        cfg["network"]={"channels":16,"blocks":1,"groups":4,"value_hidden":32}
        cfg["search"]["simulations"]=4
        cfg["resources"].update(inference_mode="shared",actor_device="cpu",
                                inference_wait_ms=5.,max_actors=2)
        cfg["run"].update(max_seconds=30.,max_updates=1,games_per_iteration=2)
        cfg["evaluation"]["interval_updates"]=1000
        cfg["opponents"].update(self=1.,history=0.,b1=0.)
        with tempfile.TemporaryDirectory() as td:
            coord=Coordinator(cfg,run_dir=td)
            try:
                result=coord.run()
                self.assertEqual(result["updates"],1)
                self.assertGreater(result["inference"]["states"],0)
                self.assertGreaterEqual(result["inference"]["max_batch"],2)
                self.assertEqual(result["inference"]["errors"],0)
            finally:coord.shutdown()

    def test_remote_batch_evaluation(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as td:
            path = self.model_file(td, "batch.pt", 3)
            server = InferenceServer(2, device="cpu", batch=8, wait_ms=1)
            try:
                registry = RemoteRegistry()
                registry.load(path, model_id="a")
                remote = RemoteEvaluator(registry, server.endpoint(0), cache_size=100)
                local_reg = ModelRegistry()
                local_reg.load(path, model_id="a")
                local = Evaluator(local_reg)
                board = np.zeros((5, 5), dtype=np.int8)
                board[2, 2] = 1
                requests = [(board, 1, 5, 3), (board, 2, 5, 3), (board, 1, 5, 3)]
                out = remote.evaluate_batch(requests, "a")
                self.assertEqual(len(out), 3)
                for i in (0, 1):
                    b, p, n, k = requests[i]
                    direct = local.evaluate_state(b, p, n, k, "a")
                    np.testing.assert_allclose(out[i][0], direct[0],
                                               rtol=1e-5, atol=1e-7)
                    self.assertAlmostEqual(out[i][1], direct[1], places=5)
                first = server.snapshot()
                self.assertEqual(first["states"], 3)
                # 第二次调用全部命中 actor 侧缓存，不再产生网络前向
                out2 = remote.evaluate_batch(requests, "a")
                for i in range(3):
                    np.testing.assert_allclose(out2[i][0], out[i][0])
                self.assertGreaterEqual(remote.stats["cache_hits"], 3)
                second = server.snapshot()
                self.assertEqual(second["states"], 3)
                self.assertEqual(second["errors"], 0)
            finally:
                server.shutdown()

    def test_real_coordinator_batch_eval_collection(self):
        cfg = load_config("assignment1/configs/training/smoke-process.json")
        cfg["learner"].update(device="cpu", torch_threads=1, batch_size=4)
        cfg["network"] = {"channels": 16, "blocks": 1, "groups": 4, "value_hidden": 32}
        cfg["search"]["simulations"] = 4
        cfg["search"]["batch_eval"] = True
        cfg["search"]["batch_eval_leaves"] = 4
        cfg["resources"].update(inference_mode="shared", actor_device="cpu",
                                inference_wait_ms=5., max_actors=2)
        cfg["run"].update(max_seconds=30., max_updates=1, games_per_iteration=2)
        cfg["evaluation"]["interval_updates"] = 1000
        cfg["opponents"].update(self=1., history=0., b1=0.)
        with tempfile.TemporaryDirectory() as td:
            coord = Coordinator(cfg, run_dir=td)
            try:
                result = coord.run()
                self.assertEqual(result["updates"], 1)
                self.assertGreater(result["inference"]["states"], 0)
                self.assertEqual(result["inference"]["errors"], 0)
            finally:
                coord.shutdown()

    def test_real_pair_eval_with_batch_eval(self):
        torch.set_num_threads(1)
        from assignment1.training.actors import ActorContext

        torch.manual_seed(5)
        net_a = build_network({"channels": 16, "blocks": 1, "groups": 4, "value_hidden": 32})
        net_b = build_network({"channels": 16, "blocks": 1, "groups": 4, "value_hidden": 32})
        registry = ModelRegistry(device="cpu")
        registry.register("cand", net_a)
        registry.register("prev", net_b)
        evaluator = Evaluator(registry, max_batch=8)
        ctx = ActorContext(registry=registry, evaluator=evaluator, b1_class=None,
                           run_id="pair-eval", search={})
        result = run_pair_eval(
            ctx, rules=[{"n": 5, "k": 3}],
            candidate={"kind": "net", "model_id": "cand", "path": None},
            opponent={"kind": "net", "model_id": "prev", "path": None},
            openings_per_rule=1, seed=11,
            search_cfg={"simulations": 4, "c_puct": 1.5, "max_nodes": 20000,
                        "time_limit_s": 0.0, "tactical_checks": True,
                        "batch_eval": True, "batch_eval_leaves": 2})
        self.assertEqual(result.games, 2)
        self.assertEqual(result.faults, 0)
        self.assertFalse(result.truncated)
        self.assertEqual(len(result.pair_scores), 1)

    def test_parallel_eval_runner_on_workers(self):
        cfg = load_config("assignment1/configs/training/smoke-process.json")
        cfg["learner"].update(device="cpu", torch_threads=1, batch_size=4)
        cfg["network"] = {"channels": 16, "blocks": 1, "groups": 4, "value_hidden": 32}
        cfg["search"]["simulations"] = 2
        cfg["resources"].update(inference_mode="shared", actor_device="cpu",
                                inference_wait_ms=5., max_actors=2)
        cfg["run"].update(max_seconds=60., max_updates=1, games_per_iteration=2)
        cfg["evaluation"]["interval_updates"] = 1000
        cfg["opponents"].update(self=1., history=0., b1=0.)
        with tempfile.TemporaryDirectory() as td:
            coord = Coordinator(cfg, run_dir=td)
            try:
                coord.setup()
                coord.start_workers()
                entry = coord._checkpoint(accept=False, metrics={"eval_candidate": True})
                candidate = {"kind": "net", "model_id": entry["checkpoint_id"],
                             "path": entry["path"]}
                accepted = {"kind": "net", "model_id": coord.accepted["checkpoint_id"],
                            "path": coord.accepted["path"]}
                search_cfg = {"simulations": 2, "c_puct": 1.5, "max_nodes": 20000,
                              "time_limit_s": 0.0, "tactical_checks": True,
                              "batch_eval": True, "batch_eval_leaves": 2}
                _groups, games = build_eval_games(
                    rules=[{"n": 5, "k": 3}], candidate=candidate, opponent=accepted,
                    openings_per_rule=1, seed=5, search_cfg=search_cfg)
                runner = coord._eval_runner()
                self.assertIsNotNone(runner)
                results = runner(games, None)
                self.assertEqual(len(results), 2)
                for winner, fault in results:
                    self.assertIsNone(fault)
                    self.assertIn(winner, (0, 1, 2))
                # 第二次派发：验证响应队列没有残留（协议不会被污染）
                results2 = runner(games, None)
                self.assertEqual(len(results2), 2)
                self.assertTrue(all(f is None for _, f in results2))
            finally:
                coord.shutdown()

    def test_requested_openings_never_repeat_small_board(self):
        openings=make_openings(5,32,123)
        self.assertEqual(len(openings),6)
        self.assertEqual(len(set(openings)),6)

    def test_rollback_restores_evicted_accepted_data(self):
        cfg=load_config("assignment1/configs/training/smoke.json")
        cfg["learner"]["device"]="cpu"
        with tempfile.TemporaryDirectory() as td:
            coord=Coordinator(cfg,run_dir=td).setup()
            try:
                coord.replay.save_and_add(coord.shards_dir,[sample(game_id="accepted")],
                    checkpoint_id=coord.accepted["checkpoint_id"])
                coord._checkpoint(accept=True)
                coord.replay.capacity=1
                coord.replay.save_and_add(coord.shards_dir,[sample(game_id="failed")],
                    checkpoint_id="failed")
                coord._rollback(PairResult())
                self.assertEqual(coord.replay.total_positions,1)
                batch=coord.replay.sample_batch(1,coord.rng)
                self.assertEqual(batch["meta"][0]["game_id"],"accepted")
            finally:coord.shutdown()

    def test_shared_actor_import_graph_is_torch_free(self):
        """共享推理 actor 导入链不得加载 torch（Windows spawn 内存/启动回归）。"""
        root = Path(__file__).resolve().parents[3]
        code = (
            "import sys\n"
            "import assignment1.training.actors as actors\n"
            "import assignment1.training.inference_server as server\n"
            "ctx = actors.ActorContext(registry=None, evaluator=object(), b1_class=object,\n"
            "                          run_id='x', search={})\n"
            "ctx.adapter('model-id')\n"
            "assert 'torch' not in sys.modules\n"
            "print('torch-free')\n")
        result = subprocess.run([sys.executable, "-c", code], cwd=str(root),
                                capture_output=True, text=True, timeout=180)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("torch-free", result.stdout)

if __name__=="__main__":unittest.main()
