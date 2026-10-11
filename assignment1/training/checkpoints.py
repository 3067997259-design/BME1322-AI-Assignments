# -*- coding: utf-8 -*-
"""checkpoint 原子保存、恢复与 accepted 指针。

一个 checkpoint 至少保存（TRAINING_IMPLEMENTATION_PLAN.md §4）：

- 网络参数及架构/schema、配置、代码/数据版本；
- 优化器/scaler 状态、更新步数；
- Python/NumPy/PyTorch(CPU/CUDA) RNG、数据采样器状态；
- replay 分片索引与采样权重、对手池 manifest、发布模型 ID；
- 评估证据与父 checkpoint ID。

写入先落临时目录，再原子 rename/替换；accepted 指针单独原子写，避免中断写坏
“上一个可用版本”。审计序号与累计计算量单调增长，不随参数回滚。
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .network import ARCH_SCHEMA


class CheckpointError(RuntimeError):
    pass


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state):
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def checkpoint_id(update, model_sha, state_sha=None):
    if state_sha:
        return f"ckpt-{update:07d}-{model_sha[:8]}-{state_sha[:8]}"
    return f"ckpt-{update:07d}-{model_sha[:10]}"


def save_checkpoint(run_dir, *, update, model, learner, cfg, replay_index,
                    opponent_manifest, evidence=None, parent=None,
                    audit=None, metrics=None, extra=None):
    """保存一个完整 checkpoint，返回 manifest 条目（含模型与状态内容哈希）。

    checkpoint ID 同时包含模型权重哈希与完整状态哈希，因此“同权重、不同
    replay/RNG/优化器状态”会保存成不同 checkpoint，不会被错误复用。
    """
    run_dir = Path(run_dir)
    ckpt_root = run_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=".tmp-ckpt-", dir=str(ckpt_root)))
    try:
        model_payload = {
            "schema": "gomoku-model/v1",
            "arch": model.arch_config(),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "update": int(update),
        }
        model_path = tmp_dir / "model.pt"
        torch.save(model_payload, model_path)
        model_sha = _sha256_file(model_path)

        state_payload = {
            "schema": "gomoku-checkpoint/v1",
            "update": int(update),
            "learner": learner.state_dict() if learner is not None else None,
            "rng": rng_state(),
            "replay_index": list(replay_index or []),
            "opponent_manifest": opponent_manifest,
            "evidence": evidence,
            "parent": parent,
            "audit": audit or {},
            "config": _config_fingerprint(cfg),
            "code_version": _code_version(),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "extra": extra or {},
        }
        state_path = tmp_dir / "state.pt"
        torch.save(state_payload, state_path)
        state_sha = _sha256_file(state_path)

        cid = checkpoint_id(update, model_sha, state_sha)
        meta = {
            "checkpoint_id": cid,
            "update": int(update),
            "parent": parent,
            "model_sha256": model_sha,
            "state_sha256": state_sha,
            "model_file": "model.pt",
            "created_at": state_payload["created_at"],
            "metrics": metrics or {},
        }
        (tmp_dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        final_dir = ckpt_root / cid
        if final_dir.exists():
            # 内容哈希相同则视为同一 checkpoint；否则拒绝覆盖
            existing = json.loads((final_dir / "meta.json").read_text(encoding="utf-8"))
            if existing.get("model_sha256") == model_sha:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                existing.setdefault("path", str(final_dir / "model.pt"))
                existing["dir"] = str(final_dir)
                return existing
            raise CheckpointError(f"checkpoint id collision: {cid}")
        os.replace(tmp_dir, final_dir)
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    entry = dict(meta)
    entry["path"] = str(final_dir / "model.pt")
    entry["dir"] = str(final_dir)
    return entry


def _config_fingerprint(cfg):
    subset = {k: v for k, v in cfg.items() if not k.startswith("_")}
    payload = json.dumps(subset, sort_keys=True, ensure_ascii=False)
    return {"sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
            "source": cfg.get("_source")}


def _code_version():
    root = Path(__file__).resolve().parent
    def digest(name):
        p = root / name
        return _sha256_file(p) if p.is_file() else None
    return {name: digest(name) for name in
            ("config.py", "encoding.py", "network.py", "evaluator.py",
             "puct.py", "samples.py", "replay.py", "opponents.py",
             "actors.py", "learner.py", "checkpoints.py", "evaluation.py",
             "coordinator.py", "behavior_cloning.py", "b1_stage.py", "cli.py",
             "inference_server.py", "b1_policy.py", "b1_evaluation.py",
             "tactics.py", "openings.py")}


def load_checkpoint(path):
    """读取 model.pt 与同目录 state.pt；路径可以指向目录或 model.pt。"""
    path = Path(path)
    ckpt_dir = path if path.is_dir() else path.parent
    model_path = ckpt_dir / "model.pt"
    if not model_path.is_file():
        raise CheckpointError(f"model.pt not found under {ckpt_dir}")
    meta_path = ckpt_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    model_payload = torch.load(model_path, map_location="cpu", weights_only=False)
    if model_payload.get("schema") != "gomoku-model/v1":
        raise CheckpointError("unsupported model payload schema")
    if model_payload["arch"].get("schema") != ARCH_SCHEMA:
        raise CheckpointError("unsupported arch schema")
    state_payload = None
    state_path = ckpt_dir / "state.pt"
    if state_path.is_file():
        state_payload = torch.load(state_path, map_location="cpu", weights_only=False)
    return {"meta": meta, "model": model_payload, "state": state_payload,
            "dir": str(ckpt_dir), "model_path": str(model_path)}


def write_accepted(run_dir, entry):
    """原子写 accepted 指针（含模型哈希）。"""
    run_dir = Path(run_dir)
    pointer = {
        "checkpoint_id": entry["checkpoint_id"],
        "model_sha256": entry["model_sha256"],
        "path": entry.get("path", str(Path(entry["dir"]) / "model.pt")),
        "dir": entry["dir"],
        "update": entry.get("update"),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_text(run_dir / "accepted.json",
                       json.dumps(pointer, ensure_ascii=False, indent=2))
    return pointer


def read_accepted(run_dir):
    path = Path(run_dir) / "accepted.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def list_checkpoints(run_dir):
    root = Path(run_dir) / "checkpoints"
    if not root.is_dir():
        return []
    out = []
    for d in sorted(root.iterdir()):
        meta = d / "meta.json"
        if d.is_dir() and meta.is_file():
            record = json.loads(meta.read_text(encoding="utf-8"))
            record["dir"] = str(d)
            record.setdefault("path", str(d / "model.pt"))
            out.append(record)
    return out
