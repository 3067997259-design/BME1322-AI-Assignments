# -*- coding: utf-8 -*-
"""训练样本 schema、校验与分片存储。

每条样本（TRAINING_IMPLEMENTATION_PLAN.md §3.3）保存：
schema、规则 N/K、game_id、opening_family、ply、当前方、状态、掩码、
实际动作、π（可有可无）、z（可有可无）、policy_target_kind、双方模型版本、
teacher_id、模型版本滞后、搜索配置与实际预算、seed。

落盘格式：每个分片一个 ``.npz``（数组）+ 内嵌 JSON 元数据；写入先落到
临时文件，校验通过后 ``os.replace`` 原子发布。分片 ID 取文件内容哈希，
manifest 引用哈希而非可覆盖文件名。
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .config import MAX_BOARD
from .encoding import EMPTY, BLACK, WHITE, NUM_ACTIONS, board_to_array

SAMPLE_SCHEMA = "gomoku-sample/v1"
SHARD_SCHEMA = "gomoku-shard/v1"
POLICY_TARGET_KINDS = ("search_pi", "teacher_action", "optimal_set", "none")
SOURCES = ("self", "matchup", "teacher", "endgame")
PLAYERS = (BLACK, WHITE)


class SampleError(ValueError):
    """样本/分片不符合 schema。"""


def _fail(msg):
    raise SampleError(msg)


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _check_finite_num(v, name):
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        _fail(f"{name} must be a number")
    f = float(v)
    if not np.isfinite(f):
        _fail(f"{name} must be finite")
    return f


def make_sample(*, n, k, game_id, opening_family, ply, current_player,
                state, mask, action, pi=None, z=None,
                policy_target_kind="none", source="self",
                self_version, opp_version, teacher_id=None, model_lag=0,
                search=None, seed=0):
    """构造一条样本并立即校验；返回 dict。"""
    sample = {
        "schema": SAMPLE_SCHEMA,
        "n": int(n), "k": int(k),
        "game_id": str(game_id), "opening_family": str(opening_family),
        "ply": int(ply), "current_player": int(current_player),
        "state": np.asarray(state, dtype=np.float32),
        "mask": np.asarray(mask, dtype=bool),
        "action": int(action),
        "pi": None if pi is None else np.asarray(pi, dtype=np.float32),
        "z": None if z is None else float(z),
        "policy_target_kind": policy_target_kind,
        "source": source,
        "self_version": str(self_version), "opp_version": str(opp_version),
        "teacher_id": None if teacher_id is None else str(teacher_id),
        "model_lag": int(model_lag),
        "search": dict(search or {}),
        "seed": int(seed),
    }
    validate_sample(sample)
    return sample


def validate_sample(sample):
    """严格校验单条样本；任何不一致都抛 SampleError。"""
    if not isinstance(sample, dict):
        _fail("sample must be a dict")
    if sample.get("schema") != SAMPLE_SCHEMA:
        _fail(f"schema must be {SAMPLE_SCHEMA!r}")
    n, k = sample.get("n"), sample.get("k")
    if not _is_int(n) or not (3 <= n <= MAX_BOARD):
        _fail(f"invalid n: {n!r}")
    if not _is_int(k) or not (3 <= k <= n):
        _fail(f"invalid k: {k!r}")
    if sample.get("current_player") not in PLAYERS:
        _fail("invalid current_player")
    if not _is_int(sample.get("ply")) or sample["ply"] < 1:
        _fail("ply must be a positive int")
    for key in ("game_id", "opening_family", "self_version", "opp_version"):
        if not isinstance(sample.get(key), str) or not sample[key]:
            _fail(f"{key} must be a non-empty string")
    if sample.get("source") not in SOURCES:
        _fail(f"invalid source: {sample.get('source')!r}")
    if sample.get("policy_target_kind") not in POLICY_TARGET_KINDS:
        _fail(f"invalid policy_target_kind: {sample.get('policy_target_kind')!r}")

    state = np.asarray(sample.get("state"), dtype=np.float32)
    if state.shape != (5, MAX_BOARD, MAX_BOARD):
        _fail(f"state shape must be (5,{MAX_BOARD},{MAX_BOARD}), got {state.shape}")
    if not np.all(np.isfinite(state)):
        _fail("state contains non-finite values")

    mask = np.asarray(sample.get("mask"), dtype=bool)
    if mask.shape != (NUM_ACTIONS,):
        _fail(f"mask shape must be ({NUM_ACTIONS},), got {mask.shape}")
    # 掩码必须与实际 N×N 有效区域一致（外部为 False）
    outer = np.zeros((MAX_BOARD, MAX_BOARD), dtype=bool)
    outer[n:, :] = True
    outer[:, n:] = True
    if np.any(mask.reshape(MAX_BOARD, MAX_BOARD)[outer]):
        _fail("mask has legal cells outside the N×N board")

    action = sample.get("action")
    if not _is_int(action) or not (0 <= action < NUM_ACTIONS):
        _fail(f"invalid action: {action!r}")
    if not mask[action]:
        _fail(f"action {action} is not legal under the mask")

    pi = sample.get("pi")
    kind = sample["policy_target_kind"]
    if pi is None:
        if kind != "none":
            _fail("pi is None but policy_target_kind is not 'none'")
    else:
        pi = np.asarray(pi, dtype=np.float32)
        if pi.shape != (NUM_ACTIONS,):
            _fail(f"pi shape must be ({NUM_ACTIONS},), got {pi.shape}")
        if np.any(pi < -1e-6):
            _fail("pi has negative entries")
        if np.any(pi[~mask] > 1e-6):
            _fail("pi has mass on illegal actions")
        total = float(pi[mask].sum())
        if abs(total - 1.0) > 1e-4:
            _fail(f"pi must sum to 1 over the mask, got {total}")
        if kind == "none":
            _fail("pi is set but policy_target_kind is 'none'")

    z = sample.get("z")
    if z is not None:
        if not isinstance(z, (int, float)) or isinstance(z, bool):
            _fail("z must be a number or None")
        if not np.isfinite(float(z)):
            _fail("z must be finite")
        if float(z) not in (-1.0, 0.0, 1.0):
            _fail(f"z must be one of -1/0/1, got {z}")

    model_lag = sample.get("model_lag")
    if not _is_int(model_lag) or model_lag < 0:
        _fail("model_lag must be a non-negative int")

    search = sample.get("search")
    if not isinstance(search, dict):
        _fail("search must be a dict")
    for key in ("simulations", "time_limit_s"):
        if key in search and search[key] is not None:
            _check_finite_num(search[key], f"search.{key}")
    return sample


# ---------------------------------------------------------------- 分片

def samples_to_arrays(samples):
    if not samples:
        raise SampleError("cannot serialize an empty shard")
    for s in samples:
        validate_sample(s)
    states = np.stack([s["state"] for s in samples]).astype(np.float32)
    masks = np.stack([s["mask"] for s in samples]).astype(bool)
    pis = np.stack([
        s["pi"] if s["pi"] is not None else np.zeros(NUM_ACTIONS, dtype=np.float32)
        for s in samples]).astype(np.float32)
    actions = np.asarray([s["action"] for s in samples], dtype=np.int64)
    zs = np.asarray([
        np.nan if s["z"] is None else float(s["z"]) for s in samples], dtype=np.float32)
    meta = [{k: v for k, v in s.items()
             if k not in ("state", "mask", "pi")} for s in samples]
    return {"states": states, "masks": masks, "pis": pis,
            "actions": actions, "zs": zs, "meta_json": json.dumps(meta)}


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_shard(shard_dir, samples, *, name_hint="shard"):
    """写入分片并返回 manifest 条目（含内容哈希）。

    先写临时文件，读回校验后原子替换。
    """
    shard_dir = Path(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    arrays = samples_to_arrays(samples)
    serialized = np.array(arrays["meta_json"])
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", suffix=".npz", dir=str(shard_dir))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        np.savez_compressed(
            tmp, states=arrays["states"], masks=arrays["masks"], pis=arrays["pis"],
            actions=arrays["actions"], zs=arrays["zs"],
            meta_json=serialized, schema=np.array(SHARD_SCHEMA))
        # 读回校验
        count, sources = _verify_npz(tmp)
        digest = _sha256_file(tmp)
        final = shard_dir / f"{name_hint}-{digest[:12]}.npz"
        os.replace(tmp, final)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    return {"file": final.name, "sha256": digest, "count": count,
            "sources": sources, "schema": SHARD_SCHEMA}


def _verify_npz(path):
    with np.load(path, allow_pickle=False) as data:
        if str(data["schema"]) != SHARD_SCHEMA:
            _fail("shard schema mismatch")
        states = data["states"]
        masks = data["masks"]
        pis = data["pis"]
        actions = data["actions"]
        zs = data["zs"]
        meta = json.loads(str(data["meta_json"]))
    count = len(actions)
    if states.shape != (count, 5, MAX_BOARD, MAX_BOARD):
        _fail("states array shape mismatch")
    if masks.shape != (count, NUM_ACTIONS) or pis.shape != (count, NUM_ACTIONS):
        _fail("mask/pi array shape mismatch")
    if zs.shape != (count,) or len(meta) != count:
        _fail("z/meta length mismatch")
    sources = {}
    for i in range(count):
        sample = {
            "schema": SAMPLE_SCHEMA, "state": states[i], "mask": masks[i],
            "pi": None if meta[i]["policy_target_kind"] == "none" else pis[i],
            "action": int(actions[i]),
            "z": None if np.isnan(zs[i]) else float(zs[i]),
            **meta[i],
        }
        validate_sample(sample)
        sources[sample["source"]] = sources.get(sample["source"], 0) + 1
    return count, sources


def verify_shard(path):
    """只做校验并返回 (count, sources)，不构造完整样本列表。"""
    return _verify_npz(Path(path))


def read_shard(path):
    """读回分片并做完整校验；损坏则抛 SampleError。"""
    path = Path(path)
    try:
        with np.load(path, allow_pickle=False) as data:
            if str(data["schema"]) != SHARD_SCHEMA:
                _fail("shard schema mismatch")
            states = data["states"]
            masks = data["masks"]
            pis = data["pis"]
            actions = data["actions"]
            zs = data["zs"]
            meta = json.loads(str(data["meta_json"]))
    except SampleError:
        raise
    except Exception as exc:  # noqa: BLE001 - 统一转成可诊断错误
        raise SampleError(f"cannot read shard {path.name}: {exc!r}") from exc
    count = len(actions)
    out = []
    for i in range(count):
        sample = {
            "schema": SAMPLE_SCHEMA, "state": np.asarray(states[i], dtype=np.float32),
            "mask": np.asarray(masks[i], dtype=bool),
            "pi": None if meta[i]["policy_target_kind"] == "none"
            else np.asarray(pis[i], dtype=np.float32),
            "action": int(actions[i]),
            "z": None if np.isnan(zs[i]) else float(zs[i]),
            **meta[i],
        }
        validate_sample(sample)
        out.append(sample)
    return out


def shard_manifest(*, run_id, created_at, shards, capacity=None, parent=None):
    return {
        "schema": SHARD_SCHEMA,
        "run_id": run_id,
        "created_at": created_at,
        "shards": list(shards),
        "total_positions": sum(s["count"] for s in shards),
        "capacity_positions": capacity,
        "parent_checkpoint": parent,
    }
