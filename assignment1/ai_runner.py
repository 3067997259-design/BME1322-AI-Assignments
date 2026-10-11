"""协议 AI 的独立 spawn 进程：墙钟时限、结果分类与搜索诊断。"""
import hashlib
import importlib.util
import itertools
import json
import multiprocessing
import queue
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

_module_seq = itertools.count()
_AIS_DIR = Path(__file__).resolve().parent
BUILTIN_AI_PATH = _AIS_DIR / "gomoku_ai.py"
RANDOM_AI_PATH = _AIS_DIR / "random_ai.py"
_AI_PRESETS = {
    "MCTS 战术模拟": ("mcts", str(_AIS_DIR / "mcts_ai.py")),
    "MCTS 随机模拟": ("mcts-random", str(_AIS_DIR / "mcts_random_ai.py")),
    "基础搜索AI": ("builtin", str(BUILTIN_AI_PATH)),
    "随机AI": ("random", str(RANDOM_AI_PATH)),
    "B0 原始基线": ("b0", str(_AIS_DIR / "baselines/b0/gomoku_ai.py")),
    "一步战术AI": ("tactical", str(_AIS_DIR / "baselines/tactical_ai.py")),
}

class AILoadError(Exception):
    pass

class WorkerInitTimeout(AILoadError):
    pass

def load_ai(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise AILoadError(f"AI 文件不存在: {path}")
    name = f"_gomoku_loaded_{next(_module_seq)}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise AILoadError(f"无法加载: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        cls = module.GomokuAI
    except BaseException as exc:
        raise AILoadError(f"加载 {path} 失败: {exc!r}") from exc
    return cls, str(getattr(module, "NAME", path.parent.name))

def resolve_ai_choice(display):
    text = (display or "").strip()
    return _AI_PRESETS.get(text, ("file", text))

@dataclass
class AIResult:
    kind: str
    move: tuple | None
    elapsed: float | None
    error_text: str | None
    search_info: dict | None = None

def _legal(move, board):
    return (isinstance(move, tuple) and len(move) == 2
            and all(type(x) is int for x in move)
            and all(0 <= x < len(board) for x in move)
            and board[move[0]][move[1]] == 0)

def _worker_main(path, player, n, k, seed, req, res, ready):
    random.seed(seed)
    try:
        cls, name = load_ai(path)
        ai = cls(player, n, k)
        ready.put({"ok": True, "name": name})
    except BaseException as exc:
        ready.put({"ok": False, "error": repr(exc)})
        return
    while True:
        job = req.get()
        if job is None:
            return
        start = time.perf_counter()
        move, error, kind = None, None, "ok"
        try:
            move = ai.get_move([row[:] for row in job["board"]], job["last"], job["limit"])
        except BaseException as exc:
            error, kind = repr(exc), "exception"
        finished = time.perf_counter()
        if finished > job["deadline"]:
            error, kind = "超过墙钟时限", "timeout"
        elif kind == "ok" and not _legal(move, job["board"]):
            error, kind = repr(move), "illegal"
        info = getattr(ai, "last_search_info", None)
        try:
            encoded = json.dumps(info, allow_nan=False)
            info = json.loads(encoded) if isinstance(info, dict) and len(encoded) < 16384 else None
        except (TypeError, ValueError):
            info = None
        res.put({"game_id": job["game_id"], "turn_id": job["turn_id"],
                 "kind": kind, "move": move if kind == "ok" else None,
                 "elapsed": finished-start, "error_text": error, "search_info": info})

class AIWorker:
    def __init__(self, ai_path, player, n, k, t_default, game_id,
                 init_timeout_s=5.0, *, wait_ready=True, seed=0):
        self.game_id = game_id
        self._pending = None
        self._closed = False
        self.ready = False
        self.name = Path(ai_path).stem
        self.path = str(Path(ai_path).resolve())
        self.source_sha256 = hashlib.sha256(Path(self.path).read_bytes()).hexdigest()
        self._init_deadline = time.perf_counter() + init_timeout_s
        ctx = multiprocessing.get_context("spawn")
        self._req_q, self._res_q, self._ready_q = ctx.Queue(), ctx.Queue(), ctx.Queue()
        self._proc = ctx.Process(target=_worker_main,
                                 args=(self.path, player, n, k, seed,
                                       self._req_q, self._res_q, self._ready_q), daemon=True)
        self._proc.start()
        if wait_ready:
            try:
                while not self.poll_ready():
                    time.sleep(0.005)
            except BaseException:
                self.shutdown()
                raise

    def poll_ready(self):
        if self.ready:
            return True
        try:
            msg = self._ready_q.get_nowait()
        except queue.Empty:
            if time.perf_counter() >= self._init_deadline:
                raise WorkerInitTimeout("AI 初始化超时")
            if not self._proc.is_alive():
                raise AILoadError("AI 初始化进程退出")
            return False
        if not msg["ok"]:
            raise AILoadError(msg["error"])
        self.name, self.ready = msg["name"], True
        return True

    def send_move(self, board, last_opponent_move, time_limit, game_id, turn_id):
        if self._closed or not self.ready or self._pending is not None:
            raise RuntimeError("worker closed, not ready, or already busy")
        start = time.perf_counter()
        self._pending = (game_id, turn_id, start, start+time_limit)
        self._req_q.put({"board": [row[:] for row in board], "last": last_opponent_move,
                         "limit": time_limit, "deadline": start+time_limit,
                         "game_id": game_id, "turn_id": turn_id})

    def try_result(self, game_id, turn_id):
        if self._closed or self._pending is None:
            return None
        if self._pending[:2] != (game_id, turn_id):
            return None
        while True:
            try:
                msg = self._res_q.get_nowait()
            except queue.Empty:
                break
            if (msg.pop("game_id"), msg.pop("turn_id")) != (game_id, turn_id):
                continue
            self._pending = None
            return AIResult(**msg)
        _, _, start, deadline = self._pending
        if time.perf_counter() >= deadline:
            self._pending = None
            return AIResult("timeout", None, time.perf_counter()-start, "超过墙钟时限")
        if not self._proc.is_alive():
            self._pending = None
            return AIResult("exception", None, time.perf_counter()-start, "AI 进程意外退出")
        return None

    def shutdown(self, timeout_s=0.05):
        if self._closed:
            return
        self._closed = True
        try:
            self._req_q.put_nowait(None)
            self._proc.join(timeout_s)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(max(0.1, timeout_s))
            if self._proc.is_alive():
                self._proc.kill()
                self._proc.join(0.1)
        finally:
            self._pending = None
            for q in (self._req_q, self._res_q, self._ready_q):
                q.cancel_join_thread()
                q.close()

def start_worker_for_choice(display, n, k, t, player, game_id,
                            init_timeout_s=5.0, *, wait_ready=True):
    _, path = resolve_ai_choice(display)
    if not Path(path).is_absolute() or not Path(path).is_file():
        raise AILoadError(f"请选择有效的 AI 文件: {path}")
    return AIWorker(path, player, n, k, t, game_id, init_timeout_s,
                    wait_ready=wait_ready)
