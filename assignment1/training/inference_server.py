"""One spawn inference process batches leaves from independent actor trees.

The tree remains sequential per actor. Requests are grouped by immutable model
content, never mixing versions within a forward. CPU actor processes own no CUDA
model. Bounded queues and request IDs prevent late replies entering a later search.
"""
import multiprocessing as mp
import queue
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np

from .encoding import encode, legal_action_mask, masked_softmax
# 注意：不要在模块顶层导入 evaluator/network（会拉入 torch）。actor 进程会导入本
# 模块；共享推理下 actor 必须保持无 torch，ModelRegistry 由 _serve 在服务进程内导入。


class GraphForward:
    """Frozen FP32 model, fixed batch bucket, persistent capture buffers."""
    def __init__(self, model, batch):
        import torch
        # Keep bucket padding numerically consistent across cuDNN algorithms.
        # This process owns inference; it does not change learner precision.
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        self.model = model
        self.input = torch.zeros(batch, 5, 15, 15, device="cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.inference_mode():
            with torch.cuda.stream(stream):
                for _ in range(3):
                    model(self.input)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.outputs = model(self.input)

    def __call__(self, states):
        import torch
        count = len(states)
        # GroupNorm and pooling operate per example: padded rows cannot affect peers.
        self.input[:count].copy_(torch.from_numpy(states))
        self.graph.replay()
        return tuple(x[:count].float().cpu().numpy() for x in self.outputs)


def _serve(requests, responses, ready, cfg):
    try:
        import torch
        from .evaluator import ModelRegistry
        torch.set_num_threads(1)
        device = cfg["device"]
        registry = ModelRegistry(device=device, max_models=cfg.get("max_models", 4))
        graphs = OrderedDict()
        if cfg.get("cuda_graphs") and device != "cuda":
            raise ValueError("CUDA graphs require cuda inference device")
        loaded_paths = {}
        stats = {"requests": 0, "batches": 0, "states": 0, "max_batch": 0,
                 "errors": 0, "expired": 0, "forward_s": 0.0, "device": device,
                 "graph_captures": 0}
        if device == "cuda":
            # Fail at startup rather than inside an actor's first game.
            torch.empty(1, device=device)
            torch.cuda.reset_peak_memory_stats()
        ready.put({"ok": True})
    except BaseException as exc:
        ready.put({"ok": False, "error": repr(exc)})
        return

    def reply(job, **fields):
        try:
            responses[job["client"]].put_nowait({"id": job["id"], **fields})
        except queue.Full:
            stats["expired"] += 1  # dead/timed-out client; never block other actors

    def _states_of(job):
        """返回 (arr, count)；兼容单状态 state 与批量 states 两种请求。"""
        if "states" in job:
            arr = np.asarray(job["states"], dtype=np.float32)
            if arr.ndim != 4 or arr.shape[1:] != (5, 15, 15):
                raise ValueError(f"bad states shape: {arr.shape}")
        else:
            arr = np.asarray(job["state"], dtype=np.float32)[None, ...]
        return arr, int(arr.shape[0])

    def snapshot():
        result = dict(stats)
        result["mean_batch"] = stats["states"] / max(1, stats["batches"])
        result["peak_allocated_mib"] = (torch.cuda.max_memory_allocated()/2**20
                                       if device == "cuda" else 0)
        return result

    pending = None
    while True:
        first = pending if pending is not None else requests.get()
        pending = None
        if first is None or first.get("op") == "stop":
            return
        if first.get("op") == "stats":
            reply(first, ok=True, stats=snapshot())
            continue
        batch = [first]
        cap = min(cfg["batch"], len(responses) - 1)
        try:
            total_states = _states_of(first)[1] if "op" not in first else 0
        except ValueError:
            stats["errors"] += 1
            reply(first, ok=False, error="bad request payload")
            continue
        until = time.perf_counter() + cfg["wait_ms"]/1000
        while total_states < cap:
            try:
                other = requests.get(timeout=max(0, until-time.perf_counter()))
            except queue.Empty:
                break
            if other is None or other.get("op") == "stats":
                pending = other
                if other is None:  # process current requests, then exit
                    pending = {"op": "stop"}
                break
            try:
                n_states = _states_of(other)[1] if "op" not in other else 0
            except ValueError:
                batch.append(other)  # 交给后续分组报错，避免卡住队列
                continue
            if n_states and total_states + n_states > cap:
                pending = other
                break
            batch.append(other)
            total_states += n_states
        groups = defaultdict(list)
        for job in batch:
            if job.get("op") == "stop":
                continue
            stats["requests"] += 1
            if time.perf_counter() >= job["deadline"]:
                stats["expired"] += 1
                reply(job, ok=False, error="inference deadline expired")
                continue
            try:
                model_id, path = job["model_id"], job["path"]
                handle = registry.get(model_id)
                if handle is None or loaded_paths.get(model_id) != path:
                    handle = registry.load(path, model_id=model_id)
                    loaded_paths[model_id] = path
                groups[handle.content_hash].append((job, handle))
            except Exception as exc:
                stats["errors"] += 1
                reply(job, ok=False, error=repr(exc))
        # Holds handle references while processing groups even if registry LRU evicts.
        for group in groups.values():
            jobs = [x[0] for x in group]
            handle = group[0][1]
            try:
                arrays, counts = [], []
                for job in jobs:
                    arr, count = _states_of(job)
                    arrays.append(arr)
                    counts.append(count)
                states = np.concatenate(arrays, axis=0)
                state_count = int(states.shape[0])
                start = time.perf_counter()
                with torch.inference_mode():
                    if cfg.get("cuda_graphs"):
                        bucket = 1 << (state_count-1).bit_length()
                        key = (handle.content_hash, bucket)
                        if key not in graphs:
                            graphs[key] = GraphForward(handle.model, bucket)
                            stats["graph_captures"] += 1
                        graphs.move_to_end(key)
                        logits, values = graphs[key](states)
                        while len(graphs) > 16:
                            graphs.popitem(last=False)
                    else:
                        logits, values = handle.model(torch.from_numpy(states).to(handle.device))
                        logits = logits.float().cpu().numpy()
                        values = values.float().cpu().numpy()
                stats["forward_s"] += time.perf_counter()-start
                stats["batches"] += 1
                stats["states"] += state_count
                stats["max_batch"] = max(stats["max_batch"], state_count)
                offset = 0
                for job, count in zip(jobs, counts):
                    job_logits = logits[offset:offset+count]
                    job_values = values[offset:offset+count]
                    offset += count
                    if "states" in job:
                        reply(job, ok=True, logits=job_logits, values=job_values)
                    else:
                        reply(job, ok=True, logits=job_logits[0],
                              value=float(job_values[0]))
            except Exception as exc:
                stats["errors"] += len(jobs)
                for job in jobs:
                    reply(job, ok=False, error=repr(exc))
        # Keep path metadata bounded along with the registry.
        loaded_paths = {key: value for key, value in loaded_paths.items()
                        if registry.get(key) is not None}


class RemoteRegistry:
    """Only immutable checkpoint paths/IDs, no CUDA model in the actor."""
    def __init__(self):
        self.paths = OrderedDict()

    def load(self, path, model_id=None):
        resolved = str(Path(path).resolve())
        if not Path(resolved).is_file():
            raise FileNotFoundError(resolved)
        model_id = model_id or resolved
        previous = self.paths.get(model_id)
        if previous is not None and previous != resolved:
            raise ValueError("immutable model ID changed path")
        self.paths[model_id] = resolved
        self.paths.move_to_end(model_id)
        while len(self.paths) > 16:
            self.paths.popitem(last=False)
        return model_id


class RemoteEvaluator:
    def __init__(self, registry, endpoint, cache_size=20000):
        self.registry = registry
        self.requests, self.responses, self.client, self.timeout_s = endpoint
        self.sequence = 0
        self.deadline = None
        self.cache_size = cache_size
        self.cache = OrderedDict()
        self.stats = {"states": 0, "cache_hits": 0}

    def evaluate_state(self, board, player, n, k, model_id, *, use_cache=True):
        return self.evaluate_batch([(board, player, n, k)], model_id,
                                   use_cache=use_cache)[0]

    def evaluate_batch(self, requests, model_id, *, use_cache=True):
        """requests: [(board, player, n, k), ...]；一次往返完成所有未命中项。"""
        path = self.registry.paths[model_id]
        results = [None] * len(requests)
        misses = []
        for i, (board, player, n, k) in enumerate(requests):
            key = (path, model_id, n, k, int(player),
                   np.asarray(board, dtype=np.int8).tobytes())
            if use_cache and self.cache_size:
                hit = self.cache.get(key)
                if hit is not None:
                    self.cache.move_to_end(key)
                    self.stats["cache_hits"] += 1
                    results[i] = hit
                    continue
            else:
                key = None
            misses.append((i, board, player, n, k, key))
        if not misses:
            return results
        end = time.perf_counter() + self.timeout_s
        if self.deadline is not None:
            end = min(end, self.deadline)
        self.sequence += 1
        request_id = (self.client, self.sequence)
        remaining = end - time.perf_counter()
        if remaining <= 0:
            raise TimeoutError("inference budget exhausted")
        job = {"id": request_id, "client": self.client, "model_id": model_id,
               "path": path,
               "states": np.stack([encode(b, p, n, k)
                                   for _, b, p, n, k, _ in misses]),
               "deadline": end}
        self.requests.put(job, timeout=remaining)
        while True:
            remaining = end - time.perf_counter()
            if remaining <= 0:
                raise TimeoutError("inference response deadline")
            try:
                response = self.responses.get(timeout=min(.05, remaining))
            except queue.Empty:
                continue
            if response["id"] != request_id:
                continue
            if not response["ok"]:
                raise RuntimeError(response["error"])
            logits, values = response["logits"], response["values"]
            if len(logits) != len(misses) or len(values) != len(misses):
                raise RuntimeError("inference batch response size mismatch")
            for row, (i, board, player, n, k, key) in enumerate(misses):
                priors = masked_softmax(logits[row], legal_action_mask(board, n))
                result = (priors, float(values[row]))
                results[i] = result
                if key is not None:
                    self.cache[key] = result
                    if len(self.cache) > self.cache_size:
                        self.cache.popitem(last=False)
            self.stats["states"] += len(misses)
            return results

    def clear_cache(self):
        self.cache.clear()


class InferenceServer:
    def __init__(self, clients, *, device="cuda", batch=8, wait_ms=0.0,
                 queue_size=64, timeout_s=15., init_timeout_s=30., cuda_graphs=False):
        ctx = mp.get_context("spawn")
        self.requests = ctx.Queue(maxsize=queue_size)
        self.responses = [ctx.Queue(maxsize=8) for _ in range(clients+1)]
        self.ready = ctx.Queue(maxsize=1)
        self.admin = clients
        self.timeout_s = timeout_s
        self.sequence = 0
        self.closed = False
        self.proc = ctx.Process(target=_serve, args=(self.requests, self.responses, self.ready,
            {"device": device, "batch": batch, "wait_ms": wait_ms,
             "cuda_graphs": cuda_graphs}), daemon=True)
        self.proc.start()
        try:
            msg = self.ready.get(timeout=init_timeout_s)
            if not msg["ok"]:
                raise RuntimeError(msg["error"])
        except BaseException:
            self.shutdown()
            raise

    def endpoint(self, client):
        return self.requests, self.responses[client], client, self.timeout_s

    def snapshot(self):
        self.sequence += 1
        identity = ("admin", self.sequence)
        self.requests.put({"op": "stats", "client": self.admin, "id": identity}, timeout=2)
        end = time.perf_counter()+3
        while time.perf_counter() < end:
            try:
                msg = self.responses[self.admin].get(timeout=.05)
            except queue.Empty:
                if not self.proc.is_alive():
                    raise RuntimeError("inference process exited")
                continue
            if msg["id"] == identity:
                return msg["stats"]
        raise TimeoutError("inference stats timeout")

    def shutdown(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.requests.put_nowait(None)
        except queue.Full:
            pass
        self.proc.join(.5)
        if self.proc.is_alive():
            self.proc.terminate();self.proc.join(.5)
        if self.proc.is_alive():
            self.proc.kill();self.proc.join(.5)
        for q in [self.requests, self.ready, *self.responses]:
            q.cancel_join_thread();q.close()
