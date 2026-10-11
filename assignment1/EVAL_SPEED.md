# 评估并行化（EVAL-01）

日期：2026-10-04。目标：把配对评估从主进程串行 eager 前向，改为利用已启动的
actor 进程 + 共享 CUDA Graph 推理服务并行执行。**只改变评估耗时，不改变棋力结论口径。**

## 背景

PILOT-03（`PILOT_03_RESULTS.md`）1801s 中评估占 1234.6s（69%）：screen 75–145s、
confirm 289–587s。评估原先在主进程顺序执行，使用普通 eager 前向，一次 confirm 有
最多 192 局（3 规则 × 32 开局 × 2 色）。

## 设计

- `evaluation.build_eval_games` 先按与顺序评估**完全相同**的顺序/种子构建对局描述：
  规则顺序、开局族、每开局 candidate 先黑后白、seed 计算全部不变。
- `run_pair_eval(..., runner=)` 可选执行器 `runner(games, deadline) -> [(winner, fault)]`；
  `runner=None` 时行为与原来一致（主进程顺序执行），测试/smoke/无 worker 时走此路径。
- `Coordinator._eval_runner` 仅在 worker 与共享推理服务都存在时启用；`_run_eval_games`
  把单局动态派发给空闲 worker（`kind="eval_game"`），worker 复用已有 `ActorContext`
  与 `RemoteEvaluator`，最后按原顺序聚合。超期不再派发新局；在途对局因自身 deadline
  检查快速返回 exhausted；**所有响应必须收干**，否则残留响应会污染后续 self-play 协议。
- 并行路径的 candidate 先落一个检查点（`_checkpoint(accept=False)`），worker 按路径
  加载；模型内容哈希仍由共享服务隔离版本。
- 聚合仍由 `aggregate_eval_results` 单点完成，保证顺序/并行两条路径统计字段一致。

## 语义与边界

- 同一局内：种子、开局、模型、无温度无噪声、预算检查完全一致；并行只改执行时序。
- 预算截断：顺序路径会跳过后续对局；并行路径可能已提前完成少数本会被跳过的对局。
  两者都标记 `truncated=True`，`decide()` 对截断一律 `continue`，判定语义不变；
  但截断时的胜负数可能不同。**完整跑完的评估（不截断）应逐字段一致**（有单元测试）。
- worker 崩溃按实现故障处理（`CoordinatorError`），不当作棋力波动。
- `b1-stage` 评估仍走顺序路径（`b1_evaluation.py` 未传 runner）。

## 验证

- 单元：`tests/training/test_eval_parallel.py`
  - runner 与顺序路径在相同伪结果下 wins/losses/draws/pair_scores/color_detail/per_rule 完全一致；
  - 相同超期结果序列下截断聚合一致；
  - `build_eval_games` 顺序与种子（第二局 = 第一局 seed+1）；
  - 超期直接返回 exhausted，不派发。
- 集成：`tests/training/test_shared_inference.py::test_parallel_eval_runner_on_workers`
  使用真实 2 worker + 共享推理服务跑两局，并二次派发验证无残留响应。
- 全量：`python -m unittest discover -s assignment1/tests` 200 项通过、5 项 Tk 跳过。

## 实测（16 actor、共享 Graph、pilot-03 配置）

`experiments/benchmark_eval.py` 真实跑 `Coordinator.evaluate(screen)` 与 `(screen=False)`：

| 批次 | PILOT-03 顺序 | 并行后 | 加速 |
| --- | ---: | ---: | ---: |
| screen（候选 vs accepted 等） | 75 / 145s | **12.9s** | 6–11× |
| confirm（候选 vs accepted 等） | 289 / 587s | **32.5s** | 9–18× |

- screen：44 局 candidate 对局（5×5 单手开局上限 6 族）+ 两个 anchor 批次，0 故障；
- confirm：106 局 candidate 对局 + 两个 anchor 批次，0 故障；
- 证据：`experiments/results/training-speed/20261004-eval-parallel-r2/summary.json`。

预期在 1800s 试训里，评估占比从 69% 降到约 5%，训练有效时间显著上升。下一步用新
代码跑一轮真实试训验证（含恢复与晋级路径）。
