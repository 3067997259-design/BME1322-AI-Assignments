# 正式训练启动前复核

日期：2026-09-29  
结论：**暂不启动正式训练（NO-GO）。硬件具备 GPU 计算能力，但训练闭环、评估与恢复仍有阻塞。**

本次未改动 training/ 实现、原有配置、B0/B1、用户旧运行目录；新增可复现检查与独立证据。测试和短时性能检查不代表正式训练已经启动。TRAINING_READY.md 的既有 CPU 记录保留为历史，其“本机无 CUDA”“可启动”结论不能作为当前启动依据。

## 1. 真实环境与现有测试

- 当前可用解释器：C:/Users/86130/Anaconda3.0/python.exe，Python 3.13.5。
- PyTorch 2.9.1+cu126、NumPy 2.4.2；torch.cuda.is_available() 为 True。
- NVIDIA GeForce RTX 3060 Laptop GPU，6,144 MiB，驱动 566.07。已完成真实 CUDA 推理和优化器更新，不只是查看设备列表。
- 交付 .venv-training 指向 WindowsApps 下的 Python 3.13.14，当前调用报“did not find executable”。未覆盖它、未安装依赖，使用已有可用环境完成独立验证。因此本次也不声称复现了原 CPU 锁定环境。
- 原训练套件 49/49 通过。整个现有套件实际是 **118 项：113 通过、5 项 Tk 跳过**，不是 118 项均执行通过。
- 原测试通过不意味着以下集成行为正确；例如晋级测试直接调用 on_confirm，没有覆盖 on_screen -> on_confirm 的真实调度入口。

证据：
- [补充复现 JSON](experiments/results/preflight-20260929-confirmed/audit.json)
- [性能原始记录](experiments/results/preflight-20260929-confirmed/performance.json)
- [完整测试输出](zhe)
- [预算运行输出](experiments/results/preflight-20260929-confirmed/budget-run.txt)
- [预算与 checkpoint 核验](experiments/results/preflight-20260929-confirmed/budget-checkpoint.json)

JSON 保存被测 training/*.py 源码哈希；结果针对本次读取的源码。preflight-20260929/ 是首次诊断，后续完善非空 replay 的夹具后重新检查，以 preflight-20260929-confirmed/ 为准。

## 2. 必须先修复的正确性问题

### P1：晋级路径无法由正常的“明显变强”触发，采样长期使用旧模型

位置：[evaluation.py](training/evaluation.py:198)、[coordinator.py](training/coordinator.py:275)。

screening_trigger 只识别低分、锚点下降或故障。构造 candidate 16 胜 0 负，小批次仍返回 continue/no_signal；coordinator 因而不调用确认批次。单测中 on_confirm 能返回 promote，不能证明正常调度能到达它。

同时，_make_game_spec 始终取 accepted 权重，不发布在训 candidate。实际执行一次梯度更新后网络哈希已变化，但采样版本仍是更新 0 的初始版本。单独的短期滞后可以合理，**结合无法正常晋级的入口，会使主要自对弈数据长期来自初始模型**。

修复验收：明确提升和退化各自的复核入口；发布可追踪、有滞后上限的训练快照，accepted 只负责可靠回退/评估；通过真实 coordinator 路径证明强候选能晋级，actor 会采到新发布版本。

### P1：混合对手产生的样本默认不参与训练

位置：[coordinator.py](training/coordinator.py:209)、[replay.py](training/replay.py:139)。

coordinator 调 sample_batch 时不传 source_weights，replay 默认只有 self=1。同时存在 self 和 matchup 分片时，实际抽 256 条得到 self=256、matchup=0。因此表面上的 70/20/10 对手池不等于训练样本混合。

修复验收：配置明确的来源采样权重与价值/策略掩码；self 和 matchup 同时存在时均能进入应有损失；教师策略数据单独控制，统计真实 batch 来源占比。

### P1：回滚隔离和恢复 checkpoint 不可靠

位置：[coordinator.py](training/coordinator.py:125)、[coordinator.py](training/coordinator.py:419)、[replay.py](training/replay.py:121)、[checkpoints.py](training/checkpoints.py:136)。

已复现：

1. 回滚到初始 accepted（空 replay 索引），当前 replay 2 条样本回滚后仍有 2 条；keep 为空时跳过了清理。
2. accepted 索引非空时，retain_only 先从内存移除失败分片，之后 quarantine 再按哈希查找已找不到它；文件仍在活动 shards 目录，未进入 quarantine。
3. 明确指定更新 0 的 checkpoint 恢复，实际恢复到目录中的更新 1。_resume 忽略具体目标、取最大更新号；发生回滚后也可能误选更高步数的失败分支。
4. 真实 15×15 预算检查结束时有 104 个 replay position、0 次更新；final checkpoint 因模型和更新号与初始相同而复用初始目录，落盘 replay_index 仍为空。**采到的数据没有随停止状态保存。**

修复验收：模型哈希与完整训练状态 ID 分开；同权重不同 replay/RNG 必须能保存不同状态；显式 checkpoint 路径优先；run-dir 恢复使用明确 latest-live 指针而非最大 step；先隔离再重建 replay；空索引也清空；accepted 的已淘汰但仍保留文件应能恢复。补覆盖保存、回滚、停止、再恢复整个链条的测试。

额外源码问题：coordinator 自己的 default_rng Generator 未进入保存/恢复流程，保存的是 NumPy 全局 RNG；恢复后随机流不能据此认定连续。pool、next_eval_update 和回滚计数也须纳入恢复审计。

### P1：统计单位错误，晋级/回滚证据会被误读

位置：[evaluation.py](training/evaluation.py:115)。

run_pair_eval 将每盘分数直接 append 到 pair_scores；bootstrap 注释要求的是每个开局交换颜色后的平均分。复现 4 个开局对、8 盘固定黑胜，得到 [1,0,1,0,1,0,1,0]，正确的配对观测应是 [0.5,0.5,0.5,0.5]。

当前开局生成还会重复抽取单步开局，且不按对称族去重；同一对称局面不能被反复当作独立证据。candidate/accepted 对 B1 的锚点评估使用不同随机开局，确认阶段也未落实必测 N/K 的退化门槛。

修复验收：每个开局对一条统计，保留棋色与规则明细；固定且可追溯的开发开局族；比较锚点用同开局；确认阶段检查故障、锚点与分规则退化，不能只看总分。

### P1：时间上限不能限制正在进行的采样/评估

位置：[coordinator.py](training/coordinator.py:248)、[actors.py](training/actors.py:217)、[puct.py](training/puct.py:131)。

coordinator 只在大步骤之间看预算，worker.recv() 没传 timeout。actor job 没有实际绝对 deadline；PUCT 只在每轮模拟之前检查时限，叶推理/遍历中的超限也没有完整传播。eval 同样没有训练总预算的取消路径。

真实配置 15×15 K=5、16 模拟/步、1 局、max_seconds=2：coordinator 运行 **6.149 秒**，产生 104 步棋后才停，梯度更新 0。见预算证据。不能把这一上限当作可靠的作业墙钟约束。

修复验收：剩余预算沿 coordinator/job/game/search/eval 传播；worker 超期可终止并回收；截断局不导出正常 z；保留可恢复的停止状态。做真实 spawn 超时和无孤儿进程验证。

### P1：同内容模型的新别名没有注册

位置：[evaluator.py](training/evaluator.py:80)。

ModelRegistry.load 命中文件内容缓存时直接返回旧 handle，没有将新 model_id 映射到它。相同模型文件分别以 first、second 加载后，get(first) 存在，get(second) 为 None。不同角色加载相同权重时可能出现 unknown model_id；不能用“内容缓存命中”代替别名注册。

修复验收：内容复用与 ID 映射分别维护；淘汰内容时同步清理全部别名，避免悬空映射和无界模型保留。

### P2：热身与若干配置存在，但未接进运行路径

warmstart_step 方法存在，但正常 coordinator 不调用它、不生成专门 B1 教师动作样本；teacher-warmstart 配置里的 warmstart_steps 没有形成实际热身阶段。batch_eval、资源设备等配置也不能按名称推断已生效。

修复验收：从 CLI 启动热身配置，日志必须证明 teacher_action 样本进入 warmstart_step、价值头不被教师分数训练，然后切换正常自对弈。未实现的开关应明确拒绝或报告未实现，不可静默忽略。

## 3. 实测性能：瓶颈不是“没有 GPU”

同一 64ch×4 blocks 网络、合法编码状态，推理有预热，CUDA 计时同步；每项 5 次计时。训练为真实策略 CE/价值 MSE 与优化器更新，使用合成合法空盘样本，**不是长程学习效果测试**。

| 指标 | CPU 1 线程 | CPU 4 线程 | RTX 3060 / 主机 1 线程 |
| --- | ---: | ---: | ---: |
| 推理 batch 1 中位延迟 | 2.41 ms | 1.40 ms | 2.60 ms |
| 推理 batch 8 中位延迟 | 13.66 ms | 6.23 ms | 4.57 ms |
| 推理 batch 32 中位延迟 | 54.58 ms | 21.19 ms | 5.64 ms |
| 训练 batch 32 吞吐 | 189 positions/s | 507 positions/s | 2,660 positions/s |
| 15×15 冷缓存 PUCT，64 次模拟 | 258 sims/s | 356 sims/s | 283 sims/s |

这是一次本地测量，不是稳定容量承诺；线程数和设备配置在表中明确区分。测得 GPU 峰值 allocated 约 60.4 MiB 仅针对这段小型基准，不代表完整 actor/replay 训练的内存上限。

### 为什么旧 PUCT 数字看起来很快

旧 benchmark 不清缓存，重复搜索同一个 5×5 空盘。本次受控重复实验：

- CPU 4 线程，5×5 冷缓存约 **504 sims/s**，重复相同搜索热缓存约 **6,545 sims/s**。
- 热缓存三次搜索实际新增网络推理状态数 **0**，cache_hits=195。
- 15×15 CPU 4 线程冷缓存约 **356 sims/s**，热重复约 **1,134 sims/s**。

因此旧 5,207 sims/s 可以是合法的缓存热路径测量，但不能用来估算新棋局训练数据吞吐。新的基准将冷、热分别报告，并按真实完成模拟数计数。

### 真实 15×15 轨迹

随机初始化网络、K=5、16 模拟/步，各直接执行一局 self-play（不是混合对手、不是正式 actor 性能承诺）：

| 设备 / 1 主机线程 | 步数 | 时间 | 完成结果 |
| --- | ---: | ---: | --- |
| CPU | 92 | 4.564 秒 | 白胜 |
| GPU | 92 | 4.443 秒 | 白胜 |

每局均保存逐手坐标、搜索次数与耗时。当前逐条叶推理下，GPU 对整局搜索收益很小。不能将该单局数值直接外推 64 模拟、2 个 actor、8 局混合对手或完整 eval 的吞吐。

### 已确认的工程瓶颈

1. [actors.py](training/actors.py:233) 与 [coordinator.py](training/coordinator.py:265) 将 actor 推理设备硬编码为 CPU；GPU learner 不会自动让采样上 GPU。
2. evaluator 虽接受批量输入，PUCT 实际每次调用单状态；inference_batch=8 并未形成跨 actor 批处理。
3. spawn actor 没有设置 torch 线程数，不能假设继承父进程的 torch_threads=4；可能发生多进程线程竞争。
4. PUCT _select 对每个候选调用 _score，里面重复 node.N.sum()；可以先计算总访问数再向量化评分，但须用同种子/预算检查选择等价。
5. actor 每次落子调用 registry.load，重复读取并哈希同一模型文件；每局固定版本时可安全地移到局开始做一次校验和加载。
6. 固定64模拟下每层Python搜索与设备往返仍有成本。GPU训练已经明显快于样本生成，先解决采样与推理聚合，不能只扩大 learner batch。

这些属于优化建议，本轮没有修改实现，也没有因为吞吐不足降低验收标准。

## 4. 修复顺序与启动门槛

先修正确性，再改性能：

1. 打通正向晋级、训练快照发布和 self/matchup 来源采样。
2. 修复完整 checkpoint ID、显式恢复、回滚隔离、Generator 状态与停止状态保存。
3. 修复配对统计、锚点/规则门槛、模型别名和 deadline 传播。
4. 接通真正的 B1 热身入口，明确各配置生效情况。
5. 显式配置 actor 设备/线程；先测 CPU 4 线程的低并发，再对照 GPU 跨 actor 小批推理。避免直接让多个进程各自占满 GPU。
6. 重建或另建固定依赖的可用研究环境；不要直接把当前 Anaconda 整套环境当作可复现发行环境。
7. 重新执行本次反例，确认失效行为消失；真实 spawn 做 15×15 采样->梯度更新->eval->保存->停止->恢复，检查 model_id、来源占比、故障率、预算和 replay 数量。

建议修复后的首次有界联调仍用 15×15 K=5、低模拟数、少量更新，再逐步提升到 mixed 的 64 模拟。**目前不提供可用于长期运行的推荐启动命令，避免把已知错误放大为训练结果。** 课程学习、历史池双循环等研究继续后置。

## 5. 复现检查

从仓库根目录，使用上述可用解释器（命令中的 python 当前指向它）：

```powershell
python -m unittest discover -s assignment1/tests -v
python -m assignment1.experiments.preflight_training --out assignment1/experiments/results/preflight-new-check
python -m assignment1.experiments.preflight_performance --out assignment1/experiments/results/preflight-new-check/performance.json
```

preflight_training 在复现阻塞时返回非零，这是审计结果，不是声称验收通过。两个脚本都拒绝覆盖同名证据。性能脚本有有限重复次数，轨迹每设备最多 40 秒（在完整搜索之间检查）。预算反例使用的配置与结果已经保存，不要重新覆盖旧目录。

测试报告证明当前测试套件通过；补充反例证明套件尚不能覆盖启动风险。最终结论以两者共同判断，而不是仅按通过测试数量判断。
