# B1 对练阶段（v2）

2026-09-30：现有模型和所有历史 run 已冻结。本次只修复训练策略并验收工程通路，**未启动或恢复训练，等待用户明确下令**。具体机制与证据见 [B1_STRATEGY_FIXES.md](B1_STRATEGY_FIXES.md)，修复前分析见 [B1_STRATEGY_REVIEW.md](B1_STRATEGY_REVIEW.md)。

仍使用一个共享策略/价值网络，按 5×5 K=3、9×9 K=4、15×15 K=5 的 20/30/50 概率混合训练。没有实施课程学习、多专家或联赛。先对 B1 训练，过关后停止待人工复核，不自动开放自对弈。

## 本阶段改变

- 搜索采用 `fixed_b1`：每次学习方动作后执行 B1 的真实回应，只在学习方的下一个决策点调用网络，价值回传不翻转。普通双方自对弈 PUCT 保留原符号语义。
- 根及内部节点执行一步获胜/唯一必挡检查；根访问数和 π 仍来自真实模拟。
- 主要验收为 candidate/accepted 分别对 B1 的同开局换色配对差值。逐规则保护，不能靠大棋盘进步掩盖小棋盘退化。
- 5×3 过关以稳定、战术正确与不退化为主；9×4 和 15×5 仍要求对 B1 得分下界超过 55%。两次完整确认只产生待复核信号。
- 开局增加合法多手前缀和 D4 家族分区；回放同步增强棋盘、策略和动作。在学习方实际访问状态抽样询问 B1，教师建议只训练策略。固定验证集及其等价位置继续排除，故障/截断局不提交任何训练标签。
- 来源层内按位置数量采样，来源权重仍为 matchup 80% / teacher 20%。`replay_ratio=2` 提供独立更新额度，不足一批的额度跨采样批次保留，并随 checkpoint 保存、恢复、回滚。

## 配置与模型来源

当前配置为 [b1-opponent-stage-v2.json](configs/training/b1-opponent-stage-v2.json)，带 `fixed-b1/v2` 标识；旧 `b1-opponent-stage.json` 仅保留为 v1 历史配置，不能用来启动新 B1Stage。

默认从 `runs/b1-cloning-final-acceptance/TEACHER_REPORT.json` 的纯 BC 第 200 步种子只读复制权重，在新目录建立新 Adam 和 replay。本阶段更新号重新从 0 计，不继承旧 RL 的更新号、优化器、RNG 或 matchup 数据。冻结教师训练集继续用于保护，BC 验证集不进入 replay。

可用 `--seed-checkpoint` 指定其他冻结权重；它是新分支的权重初始化，不是旧训练状态恢复。它不能与 `--resume` 同时使用。尚未选定下一轮权重起点。

## 收到明确启动指令后使用

以下仅为入口说明，本次没有执行这些命令。默认 BC 起点的新阶段：

```powershell
& 'C:\Users\86130\Anaconda3.0\python.exe' -m assignment1.training.cli b1-stage --config assignment1/configs/training/b1-opponent-stage-v2.json --teacher-run assignment1/runs/b1-cloning-final-acceptance --run-dir assignment1/runs/b1-opponent-pilot-02 --max-updates 800 --max-seconds 1800
```

若用户决定选用现有其他权重，在上述新阶段命令中另加 `--seed-checkpoint <冻结 checkpoint 目录>`。不能复用已存在的旧 run 目录。

v2 新阶段后续可通过同一入口恢复：

```powershell
& 'C:\Users\86130\Anaconda3.0\python.exe' -m assignment1.training.cli b1-stage --resume assignment1/runs/b1-opponent-pilot-02 --max-updates 800 --max-seconds 1800
```

更新上限是 v2 本阶段累计步数，每次实际启动重新设置墙钟预算。已因过关或保护停止的 checkpoint 不会通过普通 resume 自动解除停止。旧 `b1-opponent-pilot-01` 的 B1 replay/优化器不允许在新搜索语义下直接恢复；普通 `train`/`teacher` 也不能绕过 B1Stage 防护。

## 验证边界

修复后全量 unittest 共 178 项：173 通过，5 项 Tk 按原设置跳过。第 702 步权重的两个漏挡反例在 32/128 次模拟均通过。临时目录中的六个真实 spawn actor 与共享 CUDA Graph 完成三规则各两局、每步八次模拟的只读联调：零故障、零学习更新、参数不变、无遗留子进程。

这证明修复后的工程通路，不证明模型已经胜过 B1，也不等同于正式配置八 actor、32 次模拟的长期性能验收。历史 702 步训练、400 步 accepted 和 BC 200 步种子均保留不变。完整冻结检查与日志见 `experiments/results/b1-strategy-fixes/`。
