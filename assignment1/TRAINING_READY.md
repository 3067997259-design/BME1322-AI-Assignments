# 训练启动就绪报告（T8）

> 2026-09-30 当前 B1 阶段：策略机制已修复并完成冻结权重工程验证，见 [B1_STRATEGY_FIXES.md](B1_STRATEGY_FIXES.md)。旧模型/run 保持冻结；下一轮须使用 v2 新目录，不能沿用旧 B1 replay/优化器。用户要求修复后停下，目前未启动或恢复训练，等待明确指令。

> 2026-09-30 最新复验：**可开始有预算试训**。8 个原反例不再复现；额外恢复问题已修复，CUDA Graph 共享推理完成实测及训练/恢复。当前配置、环境和边界见 [TRAINING_GPU_REVIEW.md](TRAINING_GPU_REVIEW.md)。以下是历史记录。

> 2026-09-29 历史独立启动复核：**当前暂不启动正式训练**。发现晋级入口、数据采样、回滚/恢复和预算等阻塞，且本机实际存在可用 RTX 3060 CUDA 环境。详见 [TRAINING_PREFLIGHT.md](TRAINING_PREFLIGHT.md)。下文保留原 CPU 联调报告作为历史记录，其就绪结论已被本次复核更新。

日期：2026-09-29  
状态：**CPU 联调完成；后续启动前审计发现的问题已修复，见
[TRAINING_PREFLIGHT_FIXES.md](TRAINING_PREFLIGHT_FIXES.md)。** 本文件保留为首次 CPU
联调的历史记录，其中“本机无 CUDA/可启动”的结论不是当前启动依据；当前依据是修复记录
与 `experiments/results/preflight-fixed/audit.json`（反例全部消失）。GPU 采样性能与
15×15 正式训练吞吐仍未验收。

本文件是 [TRAINING_IMPLEMENTATION_PLAN.md](TRAINING_IMPLEMENTATION_PLAN.md) T8 的交付物，
记录实际命令、环境与真实结果，不包含估计值或伪造的 ETA。所有数字来自本机一次
真实运行，对应 `assignment1/runs/` 下的产物（该目录已被 `.gitignore` 忽略）。

## 1. 环境与设备（真实）

| 项目 | 值 |
| --- | --- |
| 操作系统 | Windows 11（10.0.26200）|
| Python | 3.13.14 |
| NumPy | 2.2.6 |
| PyTorch | 2.6.0+cpu |
| CUDA | 不可用（`torch.cuda.is_available() == False`）|
| CPU 逻辑核心 | 20 |
| 磁盘可用 | ≈ 103.6 GiB |
| 研究环境 | `assignment1/.venv-training`（独立，不进入提交）|

设备选择结果：`cpu`。**GPU 启动性能尚未验收**：本机没有可用 CUDA，
`doctor` 会给出该阻塞提示，且所有吞吐数字都是 CPU 数字，不能当作 GPU 性能。

复现环境：

```powershell
python -m venv assignment1/.venv-training
assignment1/.venv-training/Scripts/python -m pip install -r assignment1/requirements-training.txt
```

## 2. 验收命令与真实结果

### 2.1 doctor

```powershell
assignment1/.venv-training/Scripts/python -m assignment1.training.cli doctor --config assignment1/configs/training/smoke.json
```

结果：`status: ok`；张量前向/反向在 CPU 成功，测试网络 7 122 参数且全部参数获得梯度；
提示 `GPU 不可用：仅完成 CPU 正确性/联调验收，GPU 启动性能未验收`。

### 2.2 smoke（端到端联调 + 恢复）

```powershell
assignment1/.venv-training/Scripts/python -m assignment1.training.cli smoke --config assignment1/configs/training/smoke.json
```

报告：`assignment1/runs/smoke/SMOKE_REPORT.json`，`status: ok`。真实覆盖：

| 检查 | 结果 |
| --- | --- |
| 对手来源 self / history / B1 | 3 条路径各 1 局、0 故障；样本数 7 / 4 / 3 |
| 训练更新 | 2 次，loss/policy/value 均为有限值 |
| checkpoint 保存+恢复落子复现 | `ckpt-0000002-...`，恢复前后确定性落子相同（`reproduced: true`）|
| 状态机（合成结果） | promote / rollback / continue 均按预期触发 |
| 有限运行后停止再恢复 | 恢复 `updates_restored: 2`，accepted 指针正确 |

### 2.3 benchmark（CPU 真实吞吐）

```powershell
assignment1/.venv-training/Scripts/python -m assignment1.training.cli benchmark --config assignment1/configs/training/mixed.json --max-seconds 24 --batch 32 --out assignment1/runs/benchmark-cpu.json
```

网络：64 通道 × 4 残差块，317 730 参数，CPU（无 CUDA）。结果：

| 指标 | 值 |
| --- | --- |
| 训练前/后向 | 批 32，314 positions/s（10.79 s 内 3 392 个 position）|
| 推理延迟 | batch_1 3.96 ms（253 states/s）|
| 推理延迟 | batch_8 12.5 ms（640 states/s）|
| 推理延迟 | batch_32 18.6 ms（1 722 states/s）|
| PUCT（5×3，64 模拟/搜索） | 5 207 simulations/s ⚠ 缓存热路径数字 |

> ⚠ 上表最后一行的 PUCT 数字来自重复搜索同一空盘（缓存命中），**不能**用来估算新棋局
> 训练数据吞吐；启动前审计已确认这一点，新的 benchmark 分开报告冷/热缓存与
> `new_network_states`。见 [TRAINING_PREFLIGHT_FIXES.md](TRAINING_PREFLIGHT_FIXES.md)。

这些数字是**本机 CPU** 上的实测，用于调整默认并发与批量，不是 GPU 预估。
15×15 的每局成本显著更高：见 §2.5。

### 2.4 有界训练与恢复（进程内 actor）

```powershell
assignment1/.venv-training/Scripts/python -m assignment1.training.cli train --config assignment1/configs/training/smoke.json --max-updates 6 --run-dir assignment1/runs/train-smoke
assignment1/.venv-training/Scripts/python -m assignment1.training.cli train --resume assignment1/runs/train-smoke --max-updates 12
```

结果：首次 6 次更新、7 局、46 个 replay position、14 局评估、末尾 `ckpt-0000006-...`；
`--resume` 不带 `--config` 从 run 目录的 `config.json` 读取配置并继续到 12 次更新，
replay/更新步数不倒退、不重复提交样本。

### 2.5 真实进程 actor（T4/T6）

```powershell
assignment1/.venv-training/Scripts/python -m assignment1.training.cli train --config assignment1/configs/training/smoke-process.json --max-updates 6 --run-dir assignment1/runs/smoke-process
```

结果：2 个 spawn actor 进程并行采样，6 次更新、8 局、12 局评估，墙钟约 6 s；
各 actor 自行写分片，主进程按内容哈希加入 replay，停止后无残留进程。

15×15 真实进程运行：

```powershell
assignment1/.venv-training/Scripts/python -m assignment1.training.cli train --config assignment1/configs/training/mixed.json --max-seconds 90 --run-dir assignment1/runs/mixed-process
```

结果：2 个 spawn actor 在 15×15 混合规则下完成 8 局、0 故障、写出分片（约 279 positions）；
90 s 预算内 actor 初始化与首轮对局即耗尽了时间，未产生梯度更新。
**结论：15×15 的 CPU 自对弈吞吐很低，正式训练应使用 GPU 或显著提高墙钟预算；
本机未验收 15×15 的正式训练吞吐。**

## 3. 最终命令契约（与本实现一致）

```powershell
# 环境自检
assignment1/.venv-training/Scripts/python -m assignment1.training.cli doctor --config assignment1/configs/training/smoke.json

# 端到端联调（覆盖 self/history/B1、保存、恢复、状态机）
assignment1/.venv-training/Scripts/python -m assignment1.training.cli smoke --config assignment1/configs/training/smoke.json

# 有限基准
assignment1/.venv-training/Scripts/python -m assignment1.training.cli benchmark --config assignment1/configs/training/mixed.json --max-seconds 120

# 只校验配置/设备/路径/磁盘/任务覆盖
assignment1/.venv-training/Scripts/python -m assignment1.training.cli train --config assignment1/configs/training/mixed.json --dry-run

# 有上限训练与恢复（都不会无限运行）
assignment1/.venv-training/Scripts/python -m assignment1.training.cli train --config assignment1/configs/training/mixed.json --max-updates 50 --max-seconds 600
assignment1/.venv-training/Scripts/python -m assignment1.training.cli train --resume assignment1/runs/mixed --max-updates 10 --max-seconds 120
```

`train` 至少需要 `max_updates` / `max_seconds` / `max_wall_seconds` 之一为正，
配置校验会拒绝“无上限”的正式长训练命令；正式长训练预算须由使用者在
GPU 上实测后填写，本报告不提供 ETA。

## 4. 数据与配置清单

- 配置：`assignment1/configs/training/` 下 `smoke.json`、`smoke-process.json`
  （新增加，进程 actor 联调用）、`mixed.json`、`teacher-warmstart.json`、`cold-start.json`。
- 运行产物（已忽略入库）：`assignment1/runs/<name>/{checkpoints,shards,quarantine,events.jsonl,games.jsonl,config.json,accepted.json,SMOKE_REPORT.json}`。
- 依赖：`assignment1/requirements-training.txt`（torch 2.6.0、numpy 2.2.6，附独立环境说明）。
- 基础版 `assignment1/requirements.txt` 与官方裁判不受影响；训练子系统不进入单文件课程提交。

## 5. 已通过 / 未验收

已通过（真实证据见 §2）：

- 网络前向/反向、策略/价值损失、混合 N/K 批次、教师热身只训练策略。
- PUCT 选择/回传符号、终局不推理、零访问不伪造 π、按模型内容哈希隔离缓存。
- 样本 schema/校验/原子分片、来源分层采样、容量淘汰、坏分片拒收、隔离与回滚保留。
- self/history/B1 三条对手路径、整局版本固定、真实 spawn 进程、无孤儿进程。
- checkpoint 原子保存/恢复（参数、优化器、步数、RNG、replay 索引、对手 manifest）。
- 配对评估、bootstrap 判定与 promote/rollback/continue 状态机；故障触发健康告警。
- 有界运行后停止再恢复，更新步数与 replay 不重复提交。

未验收 / 明确阻塞：

- **GPU 启动性能未验收**：本机无 CUDA。
- **15×15 正式训练吞吐未验收**：CPU 上自对弈很慢（见 §2.5）。
- **课程学习对照实验未完成**：本计划只保留配置与接口，不声称课程收益；
  `course.enabled` 默认关闭，`league` 清理接口为 disabled 且未实现（按计划属后续扩展）。
- 真实棋力晋级/回滚：状态机已用确定性合成结果验证，但未以真实长期训练证明棋力变化。

到此为可启动状态；**不自动启动无上限训练，不自动上云，不提前实现复杂联赛或按棋盘大小拆专家**。
