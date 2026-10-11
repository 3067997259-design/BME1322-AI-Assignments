# PILOT-05 试训结果（发布节流后首跑）

日期：2026-10-10。配置 `configs/training/rtx3060-pilot-05.json`（相对 pilot-04 仅改 `name`、
`publish_interval 1→10`、`max_version_lag 4→25`，逐字段 diff 共 3 处），运行目录
`runs/rtx3060-pilot-05`。本机 RTX 3060 Laptop 6 GiB / 20 逻辑核 / torch 2.9.1+cu126。
**工程与训练动力证据，不是棋力晋级结论。**

```powershell
& 'C:\Users\86130\anaconda3.0\python.exe' -m assignment1.training.cli train --config assignment1/configs/training/rtx3060-pilot-05.json
```

注意：`--config` 相对**当前目录**解析（要带 `assignment1/` 前缀）；PATH 上的 `python` 无 torch，
`.venv-training` 是 CPU 版，两者都不能用于 GPU 训练。

## 运行结果

| 项 | 值 |
| --- | ---: |
| 墙钟 | 3601.4s（到 3600s 上限停止，未到 3000 更新） |
| 执行训练步（含回滚丢弃） | 2516（`audit.total_updates`；事件增量口径约 2500） |
| 最终 learner 更新（幸存计数） | 2317 |
| 最终 accepted / live | 1608 / 2317 |
| 对局 | 4960（self 3553 / history 909 / B1 498），预算截断 8、其他故障 0 |
| 学习消耗局面 | 161,024 |
| 晋级 / 回滚 | **6 / 1** |

晋级：u202（0.776）、u403（0.625）、u603（0.610）、u807（0.636）、u1200（0.683）、u1608（0.664）。
回滚：u1608 之后一次确认触发 `rule_upper_below_rollback: ['(9, 4)']`，总分 0.434，从 accepted 1608
恢复；另有 3 次 `confirm_inconclusive` 未做判定。8 局截断全部是收尾时仍在进行的 self/history 对局
（`fault: budget_exhausted`），不是评估故障。

## 发布节流效果（对照 PILOT-04）

| 指标 | PILOT-04（interval=1） | PILOT-05（interval=10） | 变化 |
| --- | ---: | ---: | ---: |
| `live_published` | 550 | 176 | -68% |
| 发布 / 步 | 0.240 | **0.070** | **-71%** |
| `version_lag_exceeded` | 374 | **0** | 消除 |
| 执行训练步 | 2296 | 2516 | +9.6% |
| 端到端步率 | 0.638 步/s | 0.699 步/s | +9.6% |
| 采样侧步率（扣评估） | 0.796 步/s | 0.903 步/s | +13.4% |
| 评估占用 | 714s（19.8%） | 814s（22.6%） | 略升 |
| 运行目录体积 | 2.29 GB | 0.89 GB | -61% |

**结论：节流按设计生效且无副作用**（0 评估故障、0 非法对局、晋级 6 次、回滚保护触发 1 次），
但端到端吞吐只提升约 10%，不是 5 分钟 smoke 暗示的 2 倍。

## 三条方法学结论

1. **5 分钟 smoke 不能预测小时级吞吐。** smoke 实测 1.311 步/s（387 步 / 301s），正式跑只有
   0.699 步/s。原因：smoke 只经历 1 次评估周期，且早期棋局短、每步更便宜。吞吐结论必须来自
   跑满预算的 run。
2. **更新号在回滚时被重置到 accepted 的编号**，所以 `finalized.updates` 是"幸存计数"
   （PILOT-04 记 1488，实际执行 2296 步）。跨 run 比较必须用 `audit.total_updates`
   （含回滚丢弃）或事件增量；用幸存计数会把 PILOT-04 丢弃的约 780 步误算成吞吐差异。
3. **评估占用随训练推进增长**：单次 confirm 从 22s 涨到 114s（模型变强、棋局变长），
   评估占比 19.8%→22.6%。评估是当前仅次于采样的第二开销。

## GPU 侧观察（与云端归因不同）

- 全程 GPU 空闲：采样中实测 SM 217 MHz / 利用率 25% / 16W（上限 2100 MHz），
  `forward_s` 占墙钟 44.4%（1598.3s / 3601.4s；PILOT-04 为 35.6%）。瓶颈在 CPU 侧单线程树遍历。
- **`graph_captures` 反而上升**：1659 → 1925（+16%），尽管发布少了 68%；每发布对应捕获
  3.0 → 10.9（云端为 3.9）。说明**发布节奏不是图重捕的主要驱动因素**；本机 6 GiB / 16 actor
  下的重捕更可能来自「桶分布 × 活跃模型版本」超出 16 个缓存位。该机制需单独测量，
  不能沿用云端"发布冲垮图缓存"的归因。
- 推理请求 1,151,758、状态 8,182,724、mean_batch 9.0、errors 0、expired 0、显存峰值 315 MiB。

## 下一步候选

1. 评估开销：`evaluation.interval_updates` 200 → 400，或缩短 confirm 开局数；需先确认不降低
   晋级判定的可靠性。
2. 图重捕机制单独测量（桶分布 vs 缓存位），不要与发布节奏混为一谈。
3. replay 容量（50k 已饱和，本跑消耗 161k 局面）。
4. 长训练与对 B1 的正式棋力验收仍需单独授权与预算。

证据：`runs/rtx3060-pilot-05/{events.jsonl,games.jsonl}`、5 分钟验证跑
`runs/rtx3060-pilot-05-smoke/`、配置 `configs/training/rtx3060-pilot-05.json`。对照命令：

```powershell
python assignment1/compare_runs.py assignment1/runs/rtx3060-pilot-04-01 assignment1/runs/rtx3060-pilot-05
```
