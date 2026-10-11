# -*- coding: utf-8 -*-
"""严格训练配置：schema 校验、规则范围与预算检查。

设计要点（TRAINING_IMPLEMENTATION_PLAN.md §2/§3/§7）：

- 配置是显式 JSON，未知键直接报错，避免拼写错误静默改变实验。
- 所有数值都在合法性检查内（3 ≤ K ≤ N ≤ 15、比例和=1、容量为正等）。
- 课程与后台双循环默认关闭；本模块只校验其接口字段，便于后续扩展。
- `resolve_rules` 把“规则混合”展开为带权重的 (N, K) 列表，供采样与评估使用。

本模块只依赖标准库，可单独导入用于配置检查。
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

CONFIG_SCHEMA = "gomoku-training-config/v1"
MAX_BOARD = 15
MIN_BOARD = 3

POLICY_TARGET_KINDS = ("search_pi", "teacher_action", "optimal_set")


class ConfigError(ValueError):
    """配置不合 schema / 超出允许范围。"""


# ------------------------------------------------------------------ 校验原语

def _fail(path, msg):
    raise ConfigError(f"{path}: {msg}")


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _check_obj(value, path):
    if not isinstance(value, dict):
        _fail(path, "must be an object")
    return value


def _check_keys(obj, allowed, path):
    extra = sorted(set(obj) - set(allowed))
    if extra:
        _fail(path, f"unknown key(s): {extra}")


def _int_field(obj, key, path, *, lo=None, hi=None, default=None, required=True):
    if key not in obj:
        if required:
            _fail(f"{path}.{key}", "missing required field")
        return default
    v = obj[key]
    if not _is_int(v):
        _fail(f"{path}.{key}", f"must be int, got {v!r}")
    if lo is not None and v < lo:
        _fail(f"{path}.{key}", f"must be >= {lo}, got {v}")
    if hi is not None and v > hi:
        _fail(f"{path}.{key}", f"must be <= {hi}, got {v}")
    return v


def _num_field(obj, key, path, *, lo=None, hi=None, default=None, required=True):
    if key not in obj:
        if required:
            _fail(f"{path}.{key}", "missing required field")
        return default
    v = obj[key]
    if not _is_num(v):
        _fail(f"{path}.{key}", f"must be a number, got {v!r}")
    v = float(v)
    if lo is not None and v < lo:
        _fail(f"{path}.{key}", f"must be >= {lo}, got {v}")
    if hi is not None and v > hi:
        _fail(f"{path}.{key}", f"must be <= {hi}, got {v}")
    return v


def _bool_field(obj, key, path, *, default=None, required=True):
    if key not in obj:
        if required:
            _fail(f"{path}.{key}", "missing required field")
        return default
    v = obj[key]
    if not isinstance(v, bool):
        _fail(f"{path}.{key}", f"must be bool, got {v!r}")
    return v


def _str_field(obj, key, path, *, default=None, required=True, choices=None):
    if key not in obj:
        if required:
            _fail(f"{path}.{key}", "missing required field")
        return default
    v = obj[key]
    if not isinstance(v, str) or not v:
        _fail(f"{path}.{key}", f"must be a non-empty string, got {v!r}")
    if choices is not None and v not in choices:
        _fail(f"{path}.{key}", f"must be one of {choices}, got {v!r}")
    return v


# ------------------------------------------------------------------ 规则混合

def validate_rule(n, k, path):
    if not _is_int(n) or not _is_int(k):
        _fail(path, "N and K must be int")
    if not (MIN_BOARD <= n <= MAX_BOARD):
        _fail(path, f"N must be within [{MIN_BOARD}, {MAX_BOARD}], got {n}")
    if not (3 <= k <= n):
        _fail(path, f"require 3 <= K <= N, got N={n}, K={k}")
    return {"n": n, "k": k}


def _rule_key(n, k):
    return f"{n}x{k}"


def resolve_rules(cfg):
    """把配置中的规则集合展开为 [{"n","k","weight"}]，权重归一化。"""
    rules = cfg["rules"]["mix"]
    out = []
    total = 0.0
    for key, weight in rules.items():
        n_s, k_s = key.lower().split("x")
        rule = validate_rule(int(n_s), int(k_s), f"rules.mix.{key}")
        if weight is None:
            weight = 1.0
        if not _is_num(weight) or weight <= 0:
            _fail(f"rules.mix.{key}", f"weight must be > 0, got {weight!r}")
        rule["weight"] = float(weight)
        total += rule["weight"]
        out.append(rule)
    if not out:
        _fail("rules.mix", "at least one NxK rule is required")
    for rule in out:
        rule["weight"] /= total
    return out


# ------------------------------------------------------------------ 各段校验

def _validate_run(sec, budgets):
    path = "run"
    _check_obj(sec, path)
    allowed = {"name", "seed", "runs_dir", "max_updates", "max_seconds",
               "max_wall_seconds", "dry_run", "prints_every",
               "games_per_iteration", "publish_interval", "max_version_lag",
               "balanced_openings", "ply_cap_factor", "record_opening_samples"}
    _check_keys(sec, allowed, path)
    _str_field(sec, "name", path)
    _int_field(sec, "seed", path, lo=0, hi=2 ** 31 - 1)
    _str_field(sec, "runs_dir", path)
    _int_field(sec, "max_updates", path, lo=0, default=0)
    _num_field(sec, "max_seconds", path, lo=0.0, default=0.0)
    _num_field(sec, "max_wall_seconds", path, lo=0.0, default=0.0)
    _bool_field(sec, "dry_run", path, default=False, required=False)
    _int_field(sec, "prints_every", path, lo=1, default=10, required=False)
    _int_field(sec, "games_per_iteration", path, lo=1, hi=10000, default=4, required=False)
    # 训练快照发布：每 publish_interval 次更新发布一次 live 快照；滞后上限 max_version_lag
    _int_field(sec, "publish_interval", path, lo=1, hi=10 ** 6, default=1, required=False)
    _int_field(sec, "max_version_lag", path, lo=1, hi=10 ** 6, default=4, required=False)
    # 自对弈动力学：balanced_openings 用 2/4 手平衡前缀替代空盘开局（压低先手优势）；
    # ply_cap_factor>0 时按 factor×n 换算手数上限，超限判和，避免大量填满棋盘的长和棋。
    _bool_field(sec, "balanced_openings", path, default=False, required=False)
    _num_field(sec, "ply_cap_factor", path, lo=0.0, hi=20.0, default=0.0, required=False)
    # 把开局前缀手数也记为样本（只有价值目标、没有 π）：恢复被前缀吃掉的那部分局面。
    _bool_field(sec, "record_opening_samples", path, default=False, required=False)
    if sec["max_updates"] == 0 and sec["max_seconds"] == 0 and sec["max_wall_seconds"] == 0:
        _fail(path, "bounded run required: set at least one of max_updates/max_seconds/max_wall_seconds")
    return sec


def _validate_network(sec):
    path = "network"
    _check_obj(sec, path)
    _check_keys(sec, {"channels", "blocks", "groups", "value_hidden"}, path)
    c = _int_field(sec, "channels", path, lo=8, hi=512)
    b = _int_field(sec, "blocks", path, lo=0, hi=32)
    g = _int_field(sec, "groups", path, lo=1, hi=c)
    if c % g:
        _fail(f"{path}.groups", f"channels % groups must be 0, got {c} % {g}")
    _int_field(sec, "value_hidden", path, lo=8, hi=1024, required=False, default=128)
    return sec


def _validate_search(sec):
    path = "search"
    _check_obj(sec, path)
    _check_keys(sec, {
        "simulations", "c_puct", "dirichlet_alpha", "dirichlet_epsilon",
        "temperature", "temperature_moves", "eval_simulations",
        "time_limit_s", "max_nodes", "batch_eval", "batch_eval_leaves",
        "opponent_mode", "tactical_checks",
        "teacher_advice_probability", "teacher_advice_max"}, path)
    _str_field(sec, "opponent_mode", path, choices=("adversarial", "fixed_b1"), required=False)
    _bool_field(sec, "tactical_checks", path, required=False)
    _num_field(sec, "teacher_advice_probability", path, lo=0., hi=1., required=False)
    _int_field(sec, "teacher_advice_max", path, lo=0, hi=1000, required=False)
    _int_field(sec, "simulations", path, lo=1, hi=100000)
    _num_field(sec, "c_puct", path, lo=0.0, hi=100.0)
    _num_field(sec, "dirichlet_alpha", path, lo=0.0, hi=10.0)
    _num_field(sec, "dirichlet_epsilon", path, lo=0.0, hi=1.0)
    _num_field(sec, "temperature", path, lo=0.0, hi=100.0)
    _int_field(sec, "temperature_moves", path, lo=0, hi=10000)
    _int_field(sec, "eval_simulations", path, lo=1, hi=100000)
    _num_field(sec, "time_limit_s", path, lo=0.0, default=0.0, required=False)
    _int_field(sec, "max_nodes", path, lo=2, hi=10 ** 9, required=False, default=20000)
    # 批量叶评估：每批收集 batch_eval_leaves 个叶子后一次前向（virtual loss）。
    # 默认关闭；开启时 batch_leaves 必须 >= 1。
    _bool_field(sec, "batch_eval", path, default=False, required=False)
    _int_field(sec, "batch_eval_leaves", path, lo=1, hi=64,
               default=8, required=False)
    return sec


def _validate_opponents(sec):
    path = "opponents"
    _check_obj(sec, path)
    _check_keys(sec, {"self", "history", "b1", "b1_path", "history_pool_max",
                      "history_add_interval", "cap_teacher_per_game",
                      "history_recent_top_n", "self_white_prob"}, path)
    s = _num_field(sec, "self", path, lo=0.0, hi=1.0)
    h = _num_field(sec, "history", path, lo=0.0, hi=1.0)
    b = _num_field(sec, "b1", path, lo=0.0, hi=1.0)
    if abs((s + h + b) - 1.0) > 1e-6:
        _fail(path, f"self+history+b1 must be 1.0, got {s + h + b}")
    _str_field(sec, "b1_path", path)
    _int_field(sec, "history_pool_max", path, lo=0, hi=1000)
    _int_field(sec, "history_add_interval", path, lo=1, hi=10 ** 6, required=False, default=1)
    _bool_field(sec, "cap_teacher_per_game", path, default=False, required=False)
    # 同源教练：0 = 旧行为（全池均匀抽）；>0 时只在最新 top_n 个晋级快照里抽。
    _int_field(sec, "history_recent_top_n", path, lo=0, hi=1000, required=False, default=0)
    # 学生执白概率（仅非自对弈局）；0.5 = 旧行为（严格交替）。
    _num_field(sec, "self_white_prob", path, lo=0.0, hi=1.0, required=False, default=0.5)
    return sec


def _validate_replay(sec):
    path = "replay"
    _check_obj(sec, path)
    _check_keys(sec, {"capacity_positions", "shard_size", "min_positions",
                      "value_targets", "source_weights", "augment_d4"}, path)
    _bool_field(sec, "augment_d4", path, required=False)
    _int_field(sec, "capacity_positions", path, lo=1, hi=10 ** 9)
    _int_field(sec, "shard_size", path, lo=1, hi=10 ** 7)
    _int_field(sec, "min_positions", path, lo=1, hi=10 ** 9)
    _bool_field(sec, "value_targets", path, default=True, required=False)
    weights = sec.get("source_weights")
    if weights is None:
        sec["source_weights"] = {"self": 0.70, "matchup": 0.20, "teacher": 0.10,
                                 "endgame": 0.0}
    else:
        if not isinstance(weights, dict) or not weights:
            _fail(f"{path}.source_weights", "must be a non-empty object")
        allowed = {"self", "matchup", "teacher", "endgame"}
        _check_keys(weights, allowed, f"{path}.source_weights")
        total = 0.0
        for key, value in weights.items():
            if not _is_num(value) or value < 0:
                _fail(f"{path}.source_weights.{key}", "must be a number >= 0")
            total += float(value)
        if total <= 0:
            _fail(f"{path}.source_weights", "at least one weight must be > 0")
        sec["source_weights"] = {k: float(v) for k, v in weights.items()}
    return sec


def _validate_learner(sec):
    path = "learner"
    _check_obj(sec, path)
    _check_keys(sec, {"batch_size", "lr", "weight_decay", "value_weight",
                      "policy_weight", "amp", "warmstart_steps",
                      "teacher_policy_weight", "grad_clip", "device", "torch_threads",
                      "replay_ratio", "lr_decay_steps", "lr_decay_factor"}, path)
    _num_field(sec, "replay_ratio", path, lo=0.1, hi=16., required=False)
    _int_field(sec, "batch_size", path, lo=1, hi=10 ** 5)
    _num_field(sec, "lr", path, lo=0.0, hi=1.0)
    # 学习率分段衰减：lr_decay_steps 为绝对更新数里程碑（严格递增），每越过一个
    # 就把 lr 乘一次 lr_decay_factor。缺省为空 → 恒定学习率（旧行为不变）。
    _num_field(sec, "lr_decay_factor", path, lo=0.01, hi=1.0, required=False, default=0.5)
    milestones = sec.get("lr_decay_steps")
    if milestones is not None:
        if (not isinstance(milestones, list) or not milestones
                or any(not _is_int(v) or v <= 0 for v in milestones)
                or any(milestones[i] >= milestones[i + 1]
                       for i in range(len(milestones) - 1))):
            _fail(f"{path}.lr_decay_steps",
                  "must be a strictly increasing list of positive integers")
    _num_field(sec, "weight_decay", path, lo=0.0, hi=1.0)
    _num_field(sec, "value_weight", path, lo=0.0, hi=1e6)
    _num_field(sec, "policy_weight", path, lo=0.0, hi=1e6)
    _bool_field(sec, "amp", path)
    _int_field(sec, "warmstart_steps", path, lo=0, hi=10 ** 6)
    _num_field(sec, "teacher_policy_weight", path, lo=0.0, hi=1e6, required=False, default=1.0)
    _num_field(sec, "grad_clip", path, lo=0.0, hi=1e6, required=False, default=1.0)
    _str_field(sec, "device", path, choices=("auto", "cpu", "cuda"), default="auto", required=False)
    _int_field(sec, "torch_threads", path, lo=1, hi=256, required=False, default=1)
    return sec


def _validate_evaluation(sec):
    path = "evaluation"
    _check_obj(sec, path)
    _check_keys(sec, {
        "interval_updates", "screen_openings", "confirm_openings",
        "screen_low", "screen_high", "anchor_drop", "promote_lower",
        "rollback_upper", "bootstrap_resamples", "confidence",
        "max_consecutive_rollbacks", "eval_time_limit_s", "anchor_required"}, path)
    _int_field(sec, "interval_updates", path, lo=1, hi=10 ** 7)
    _int_field(sec, "screen_openings", path, lo=1, hi=1000)
    _int_field(sec, "confirm_openings", path, lo=1, hi=10000)
    _num_field(sec, "screen_low", path, lo=0.0, hi=1.0, required=False, default=0.40)
    screen_high = _num_field(sec, "screen_high", path, lo=0.0, hi=1.0,
                             required=False, default=0.60)
    if screen_high <= sec["screen_low"]:
        _fail(f"{path}.screen_high",
              f"must exceed screen_low ({sec['screen_low']}), got {screen_high}")
    _num_field(sec, "anchor_drop", path, lo=0.0, hi=1.0, required=False, default=0.10)
    _num_field(sec, "promote_lower", path, lo=0.0, hi=1.0, required=False, default=0.50)
    _num_field(sec, "rollback_upper", path, lo=0.0, hi=1.0, required=False, default=0.45)
    _int_field(sec, "bootstrap_resamples", path, lo=100, hi=10 ** 6, required=False, default=2000)
    _num_field(sec, "confidence", path, lo=0.5, hi=0.999, required=False, default=0.95)
    _int_field(sec, "max_consecutive_rollbacks", path, lo=1, hi=100, required=False, default=3)
    _num_field(sec, "eval_time_limit_s", path, lo=0.0, required=False, default=0.0)
    _bool_field(sec, "anchor_required", path, default=True, required=False)
    return sec


def _validate_course(sec):
    path = "course"
    _check_obj(sec, path)
    _check_keys(sec, {"enabled", "stages"}, path)
    enabled = _bool_field(sec, "enabled", path)
    stages = sec.get("stages", [])
    if not isinstance(stages, list):
        _fail(f"{path}.stages", "must be a list")
    for i, stage in enumerate(stages):
        sp = f"{path}.stages[{i}]"
        _check_obj(stage, sp)
        _check_keys(stage, {"rules", "updates"}, sp)
        if not isinstance(stage.get("rules"), list) or not stage["rules"]:
            _fail(f"{sp}.rules", "must be a non-empty list of 'NxK'")
        for key in stage["rules"]:
            n_s, k_s = key.lower().split("x")
            validate_rule(int(n_s), int(k_s), f"{sp}.rules")
        _int_field(stage, "updates", sp, lo=1, hi=10 ** 7)
    return sec


def _validate_league(sec):
    path = "league"
    _check_obj(sec, path)
    _check_keys(sec, {"enabled", "keep_top_n", "cleanup_interval",
                      "openings_per_pair", "max_device_seconds"}, path)
    _bool_field(sec, "enabled", path)
    _int_field(sec, "keep_top_n", path, lo=1, hi=1000)
    _int_field(sec, "cleanup_interval", path, lo=0, hi=10 ** 7)
    _int_field(sec, "openings_per_pair", path, lo=1, hi=1000, required=False, default=1)
    _num_field(sec, "max_device_seconds", path, lo=0.0, required=False, default=60.0)
    return sec


def _validate_resources(sec):
    path = "resources"
    _check_obj(sec, path)
    _check_keys(sec, {"max_actors", "actor_mode", "device", "bounded_queue",
                      "inference_batch", "job_timeout_s", "actor_init_timeout_s",
                      "actor_device", "actor_torch_threads", "inference_mode",
                      "inference_wait_ms", "inference_timeout_s", "inference_cuda_graphs"}, path)
    _int_field(sec, "max_actors", path, lo=1, hi=64)
    _str_field(sec, "actor_mode", path, choices=("inprocess", "process"))
    _str_field(sec, "device", path, choices=("auto", "cpu", "cuda"))
    _str_field(sec, "actor_device", path, choices=("auto", "cpu", "cuda"),
               default="cpu", required=False)
    _int_field(sec, "actor_torch_threads", path, lo=1, hi=256, default=1, required=False)
    _bool_field(sec, "inference_cuda_graphs", path, default=False, required=False)
    if sec.get("inference_cuda_graphs") and sec.get("inference_mode") != "shared":
        _fail(path, "inference_cuda_graphs requires shared inference")
    _str_field(sec, "inference_mode", path, choices=("local", "shared"),
               default="local", required=False)
    _num_field(sec, "inference_wait_ms", path, lo=0., hi=100.,
               default=0., required=False)
    _num_field(sec, "inference_timeout_s", path, lo=0.1, hi=300.,
               default=15., required=False)
    if sec.get("inference_mode", "local") == "shared" and sec["actor_mode"] != "process":
        _fail(path, "shared inference requires process actors")
    _int_field(sec, "bounded_queue", path, lo=1, hi=10 ** 6)
    _int_field(sec, "inference_batch", path, lo=1, hi=10 ** 5)
    _num_field(sec, "job_timeout_s", path, lo=0.0, required=False, default=0.0)
    _num_field(sec, "actor_init_timeout_s", path, lo=0.0, required=False, default=30.0)
    return sec


_SECTIONS = {
    "run": _validate_run,
    "network": _validate_network,
    "search": _validate_search,
    "opponents": _validate_opponents,
    "replay": _validate_replay,
    "learner": _validate_learner,
    "evaluation": _validate_evaluation,
    "course": _validate_course,
    "league": _validate_league,
    "resources": _validate_resources,
}


def _validate_b1_stage(sec):
    _check_obj(sec, "b1_stage")
    _check_keys(sec, {"schema", "rule_regression_margin", "rollback_drop", "small_board_floor"}, "b1_stage")
    _str_field(sec, "schema", "b1_stage", choices=("fixed-b1/v2",))
    for key, default in (("rule_regression_margin", .05), ("rollback_drop", .10),
                         ("small_board_floor", .45)):
        sec[key] = _num_field(sec, key, "b1_stage", lo=0., hi=1., default=default, required=False)


def validate_config(cfg):
    """校验并返回规范化后的配置 dict（原地填充默认值）。"""
    if not isinstance(cfg, dict):
        _fail("<root>", "config must be an object")
    _check_keys(cfg, set(_SECTIONS) | {"schema", "rules", "b1_stage"}, "<root>")
    if cfg.get("schema") != CONFIG_SCHEMA:
        _fail("schema", f"must be {CONFIG_SCHEMA!r}, got {cfg.get('schema')!r}")

    rules = cfg.get("rules")
    _check_obj(rules, "rules")
    # 允许对已规范化的配置再次校验（resolved 是校验产物，不是输入字段）
    rules.pop("resolved", None)
    _check_keys(rules, {"mix", "eval_names"}, "rules")
    if not isinstance(rules.get("mix"), dict):
        _fail("rules.mix", "must be an object of 'NxK' -> weight")
    # 触发规则校验
    resolved = resolve_rules(cfg)
    rules["resolved"] = resolved

    eval_names = rules.get("eval_names")
    if eval_names is not None:
        if not isinstance(eval_names, list) or not eval_names:
            _fail("rules.eval_names", "must be a non-empty list of 'NxK'")
        for key in eval_names:
            if not isinstance(key, str):
                _fail("rules.eval_names", "entries must be strings")
            n_s, k_s = key.lower().split("x")
            validate_rule(int(n_s), int(k_s), f"rules.eval_names[{key}]")

    for name, validator in _SECTIONS.items():
        if name not in cfg:
            _fail(name, "missing required section")
        if name == "run":
            validator(cfg[name], cfg["run"])
        else:
            validator(cfg[name])
    if "b1_stage" in cfg:
        _validate_b1_stage(cfg["b1_stage"])
        if (cfg["search"].get("opponent_mode") != "fixed_b1"
                or not cfg["search"].get("tactical_checks", True)
                or not cfg["replay"].get("augment_d4")):
            _fail("b1_stage", "v2 requires fixed_b1 search, tactical checks and replay D4")
    elif cfg["search"].get("opponent_mode") == "fixed_b1":
        _fail("b1_stage", "fixed_b1 requires an explicit versioned B1 stage")
    return cfg


def load_config(path):
    """读取 JSON 配置；缺失/未知字段与非法范围都会报错。"""
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"config file not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"config is not valid JSON: {exc}") from exc
    cfg = copy.deepcopy(raw)
    validate_config(cfg)
    cfg["_source"] = str(p.resolve())
    return cfg


def default_config():
    """返回一份默认（mixed）配置模板；仅用于生成配置与测试。"""
    cfg = {
        "schema": CONFIG_SCHEMA,
        "rules": {"mix": {"5x3": 1.0 / 3, "9x4": 1.0 / 3, "15x5": 1.0 / 3},
                  "eval_names": ["5x3", "9x4", "15x5"]},
        "run": {"name": "mixed", "seed": 20260929, "runs_dir": "assignment1/runs",
                "max_updates": 0, "max_seconds": 600.0, "max_wall_seconds": 0.0,
                "prints_every": 10, "games_per_iteration": 4,
                "publish_interval": 1, "max_version_lag": 4},
        "network": {"channels": 64, "blocks": 4, "groups": 8, "value_hidden": 128},
        "search": {"simulations": 64, "c_puct": 1.5, "dirichlet_alpha": 0.3,
                   "dirichlet_epsilon": 0.25, "temperature": 1.0,
                   "temperature_moves": 10, "eval_simulations": 32,
                   "max_nodes": 20000, "batch_eval": False,
                   "batch_eval_leaves": 8},
        "opponents": {"self": 0.70, "history": 0.20, "b1": 0.10,
                      "b1_path": "assignment1/gomoku_ai.py",
                      "history_pool_max": 8, "history_add_interval": 1},
        "replay": {"capacity_positions": 50000, "shard_size": 512,
                   "min_positions": 512, "value_targets": True,
                   "source_weights": {"self": 0.70, "matchup": 0.20,
                                      "teacher": 0.10, "endgame": 0.0}},
        "learner": {"batch_size": 64, "lr": 0.002, "weight_decay": 0.0001,
                    "value_weight": 1.0, "policy_weight": 1.0, "amp": False,
                    "warmstart_steps": 0, "device": "auto", "torch_threads": 1},
        "evaluation": {"interval_updates": 500, "screen_openings": 8,
                       "confirm_openings": 32, "screen_low": 0.40,
                       "screen_high": 0.60, "anchor_drop": 0.10,
                       "promote_lower": 0.50, "rollback_upper": 0.45,
                       "bootstrap_resamples": 2000, "confidence": 0.95,
                       "max_consecutive_rollbacks": 3,
                       "eval_time_limit_s": 0.0},
        "course": {"enabled": False, "stages": []},
        "league": {"enabled": False, "keep_top_n": 4, "cleanup_interval": 0,
                   "openings_per_pair": 1, "max_device_seconds": 60.0},
        "resources": {"max_actors": 2, "actor_mode": "inprocess",
                      "device": "auto", "actor_device": "cpu",
                      "actor_torch_threads": 1, "bounded_queue": 64,
                      "inference_batch": 8, "actor_init_timeout_s": 30.0},
    }
    validate_config(cfg)
    return cfg
