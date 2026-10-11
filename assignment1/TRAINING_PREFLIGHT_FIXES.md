# 启动前审计修复记录

日期：2026-09-29
对象：[TRAINING_PREFLIGHT.md](TRAINING_PREFLIGHT.md) 列出的 P1/P2 问题。
方式：先修正确性，再改性能；每条给出代码位置、验证命令与真实证据。

复现命令（仓库根目录）：

```powershell
python -m assignment1.experiments.preflight_training --out assignment1/experiments/results/preflight-fixed
python -m unittest discover -s assignment1/tests/training -t .
python -m assignment1.training.cli train --config assignment1/configs/training/smoke-warmstart.json --max-updates 6 --run-dir assignment1/runs/smoke-warmstart
```

## 修复对照

### P1 正向晋级入口与训练快照发布

- `screening_trigger` 现在同时识别“明显变强”（`evaluation.screen_high`，默认 0.60）
  与“明显退化”（`screen_low`）、锚点下降和故障；强候选会进入确认批次。
- 新增 live 训练快照：coordinator 用 `run.publish_interval` 发布实际采样版本，
  `run.max_version_lag` 限制滞后；`live.json` 记录当前采样版本。accepted 仍只负责
  可靠回退/评估。
- 证据：preflight `strong_screen_never_confirms`、`actors_still_use_initial_accepted`
  两项 `blocker_reproduced=false`；样本版本为 `ckpt-0000001-...` 而非初始版本。
- 端到端调度：`_evaluate_and_apply` 的 screen→confirm→promote 路径有回归测试。

### P1 混合对手样本参与训练

- `replay.source_weights` 成为显式配置；`ReplayBuffer` 支持默认来源权重，
  coordinator 采样时传入。self/matchup 同时存在时都进入损失；教师单独由权重控制。
- batch 真实来源占比写入 `events.jsonl` 的 `update.sources`。
- 证据：preflight `matchup_ignored_by_default` 观察到 `self=208, matchup=48`。

### P1 回滚隔离、checkpoint ID 与恢复

- checkpoint ID = 更新号 + 模型哈希 + **完整状态哈希**（replay/RNG/优化器），
  同权重不同 replay/RNG 会保存为不同 checkpoint，不再复用初始目录丢数据。
- `retain_only` 在 keep 为空时也清空内存，并返回被移除分片；`quarantine_files`
  按文件名移动，不依赖已移除的内存索引。
- `_rollback` 先按 accepted 索引重建 replay，再隔离被移除分片；清空推理缓存与 live。
- 显式 checkpoint 路径优先于 run 目录；run 目录恢复使用 `live.json`（latest-live），
  不再取最大步数；replay 分片可从 `shards/` 或 `shards/quarantine/` 恢复。
- coordinator 的 `numpy.random.Generator`、`next_eval_update`、回滚计数、锚点基线
  与对手池 manifest 均随 checkpoint 保存/恢复。
- 证据：preflight `explicit_resume_ignored`（恢复更新 0）、`rollback_to_empty_replay`
  （2→0，隔离文件 2）、`rollback_file_isolation`（失败分片移入 quarantine）全部通过。

### P1 配对统计单位、开局族与门槛

- `run_pair_eval` 对每个开局交换颜色后取平均，作为一个配对观测；`color_detail`
  保留棋色/规则明细。`per_rule` 记录分规则分数。
- `make_openings` 中心优先、按 D4 对称族去重、种子决定顺序，固定可追溯；
  candidate 与 accepted 对 B1 的锚点比较使用同一开局与规则。
- 确认阶段检查故障、分规则退化（`rollback_upper`）与锚点下降，不再只看总分。
- 证据：preflight `bootstrap_unit` 得到 4 个配对均值 `[0.5]*4`。

### P1 预算传播与进程回收

- 剩余预算沿 coordinator→job→game→search→eval 传播；PUCT 在模拟选择与回传中检查
  截止，截断的模拟不计数、不伪造 π；预算耗尽的对局返回 `budget_exhausted` 且不导出 z。
- spawn actor 使用相对预算（子进程内计算截止），`recv` 超期可终止并移除该 worker。
- 证据：`budget-config` 同配置从 **6.149 s → 2.036 s** 结束，1 局截断、0 位置、
  仍保存可恢复的最终 checkpoint；进程模式 `--max-seconds 1` 有界返回、无孤儿进程。

### P1 模型别名注册

- `ModelRegistry.load` 命中内容缓存时仍登记新 `model_id`；淘汰内容时清理该 handle 的
  全部别名，避免悬空映射与无界保留。
- 证据：preflight `same_file_new_model_alias` 两个 ID 均可解析。

### P2 教师热身接入运行路径

- coordinator 在 `learner.warmstart_steps` 内生成 B1 vs B1 教师对局，记录 B1 实际动作
  one-hot 为 `teacher_action`（z 留空），调用 `learner.warmstart_step`（只训练策略）；
  达到步数后切换正常自对弈。事件日志记录 `teacher_positions`、`updates`、
  `value_head_trained=false`。
- 证据：`smoke-warmstart` CLI 运行中 `warmstart` 事件显示 5 个教师位置、4 次热身更新、
  价值头未训练，随后为 `{"self": 8}` 与含 self 的正常批次。
- `search.batch_eval=true` 未实现，配置校验直接拒绝，不再静默忽略。

### 性能（按审计建议，不降低验收标准）

- PUCT `_select` 先算一次总访问数再评分；每局只加载一次模型（移到局开始）。
- actor 设备/线程显式配置：`resources.actor_device`、`resources.actor_torch_threads`；
  `resources.device` 作为 learner/评估的默认设备。
- benchmark 分开报告 PUCT 冷缓存与热重复、以及 `new_network_states`/`cache_hits`，
  不再用缓存热路径数字估算新棋局吞吐。实测：
  - CPU（torch 2.6.0+cpu，重建后的 `.venv-training`）：训练 265 pos/s；
    15×5 冷 **184 sims/s**（195 次新推理、0 命中）vs 热重复 1602 sims/s（0 次新推理）。
  - GPU（torch 2.9.1+cu126，RTX 3060）：训练 2213 pos/s；batch 1 6.77 ms vs batch 32
    6.02 ms；15×5 冷 **187 sims/s** vs 热 1467 sims/s。
  说明瓶颈在逐叶单状态调用与 Python 搜索开销，而非缺少 GPU。
- 仍未实现：跨 actor 的叶推理批处理（`inference_batch` 只作用于训练/批量推理，
  PUCT 仍逐叶单状态调用）。该限制在 `batch_eval=true` 时明确拒绝，不作为已完成能力。

## 验证结果

- `preflight_training` 写入 `experiments/results/preflight-fixed/audit.json`，
  8 项反例全部 `blocker_reproduced=false`，退出码 0。
- 训练测试套件 67 项通过（含新增 `tests/training/test_preflight_fixes.py` 回归：
  正向晋级、配对单位、开局去重、规则/锚点门槛、来源混合、live 发布、显式恢复、
  两种回滚、别名、预算传播、教师热身、端到端晋级调度）。
- 说明：原 `.venv-training` 曾指向 WindowsApps 基础解释器；已用固定解释器重建并安装
  锁定依赖，见 [requirements-training.txt](requirements-training.txt)。

## 仍未验收（不因本次修复而改变）

- 真实 15×15 混合对手的大规模训练吞吐与显存上限；GPU 采样聚合仍逐叶单状态。
- 长期棋力晋级/回滚（状态机与调度入口已验证，真实长期棋力未证明）。
- 课程对照实验与后台双循环清理（按计划后置）。
