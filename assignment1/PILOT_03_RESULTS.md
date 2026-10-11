# PILOT-03 试训结果（速度工程后首跑）

日期：2026-10-04。配置 `configs/training/rtx3060-pilot-03.json`，运行目录
`runs/rtx3060-pilot-03-01`。**工程稳定性证据，不是棋力晋级证据。**

## 运行结果

| 项 | 值 |
| --- | ---: |
| 墙钟 | 1801s（到 `max_seconds` 上限停止） |
| 更新 | 604（上限 1000 未到） |
| 采样局面 | 40,503 |
| 对局 | 880（self 746 / B1 87 / history 47），故障 0、截断 0 |
| 模拟 | 1,345,088 |
| 晋级 / 回滚 | 2 / 0；末次筛查因预算截断未完成 |

评估事件与分数（配对得分，1 分为 candidate 全胜 accepted；anchor 为 candidate 对 B1）：

| 更新 | 阶段 | candidate vs accepted | candidate vs B1 | 耗时 pair（秒） | 决策 |
| --- | --- | ---: | ---: | --- | --- |
| 209 | screen | 0.848 | 0.025 | 58.3 / 9.5 / 7.6 | confirm |
| 209 | confirm | 0.750 | 0.050 | 218.8 / 35.4 / 34.8 | promote |
| 405 | screen | 0.475 | 0.075 | 125.8 / 10.5 / 8.9 | confirm |
| 405 | confirm | 0.662 | 0.099 | 516.8 / 35.9 / 34.0 | promote |
| 604 | screen | 0.715 | 0.000 | 138.2（预算截断） | continue |

## 时间分布与结论

- **评估合计 1234.6s，占整个 1801s 的 69%**；采样与学习只占约 550s。
- 采样端到端约 73 局面/s，与调速试验的 60→134 局面/s 区间一致：采样速度工程有效，本轮
  大部分时间被评估吃掉。
- 评估在主进程串行、使用普通 eager 前向（不走共享 CUDA Graph 服务），且 confirm 批次为
  3 规则 × 32 开局 × 2 色 = 192 局，单次可达约 10 分钟。这与 `TRAINING_GPU_REVIEW.md`
  的预判一致，是当前第一瓶颈。
- 另有发布 churn：138 次 `live_published`、98 次 `version_lag_exceeded`（每轮约 2–3 次
  检查点 + Graph 重捕获），是采样侧的次要开销。
- anchor 分数接近 0 表示该模型对冻结 B1 仍明显处于下风；晋级只说明相对 accepted 有提升，
  不能当课程棋力结论。

## 下一步候选

1. 评估提速：评估走共享推理服务并把独立对局并行到 actor 进程（预计 5–15×），或至少先把
   评估前向换成 CUDA Graph（约 3–5×）。
2. 发布节流：在 `max_version_lag` 不变的前提下减少每轮 checkpoint/Graph 重捕获。
3. 更长预算复跑，确认评估提速后的有效训练占比。

证据：`events.jsonl`（含逐评估 `elapsed_s`）、`games.jsonl`、`games`、`summary`（stdout）。
