# 仓库协作约定

仓库为 BME1322 人工智能课程个人作业。面向用户及正文使用中文；一次推进当前授权的作业阶段。

## 当前状态

- Assignment 0 已提交；不要改动其报告或 assignment-zero 标签。
- Assignment 1 已有标准库 Minimax + Alpha-Beta、Tkinter 三模式 GUI、独立 spawn worker、棋谱导出和实验工具。
- Assignment 2 与 Assignment 3 已推送 `origin/main`（提交 `35f18d3` / `2801171`，2026-11-09）。
- R0 状态与证据见 assignment1/R0_RESULTS.md；基础约束见 assignment1/PLAN.md，后续路线见 assignment1/RESEARCH_PLAN.md。
- R1 已实现无网络 UCT（随机/战术 rollout），见 assignment1/MCTS.md；training/ 已有网络、PUCT 和训练实现；原审计阻塞已复验修复，GPU Graph 共享推理与短程训练/恢复已验收，可开始有预算试训，见 assignment1/TRAINING_GPU_REVIEW.md。

- B1 行为克隆现有独立 teacher CLI，见 assignment1/BEHAVIOR_CLONING.md；区分教师阶段完成与真实棋力晋级。验证集不可混入 replay。
- BC 后的 B1-only 对练使用 b1-stage CLI，见 assignment1/B1_OPPONENT_STAGE.md；带 B1_STAGE.json 的目录不能用普通 train 恢复。过关只停止待复核，不自动开启自对弈。
- 2026-09-30 B1 策略修复见 assignment1/B1_STRATEGY_FIXES.md：旧模型/run 冻结，v2 折叠固定 B1 回合并做配对分规则保护；旧 B1 replay/优化器不得在 v2 下 resume。新入口配置为 b1-opponent-stage-v2.json，只能在新目录导入旧权重。本次仅授权修复与工程检查；等待用户明确指令再启动或恢复训练，回查保持停用。
- 2026-10-04 采样速度工程见 assignment1/BATCH_EVAL.md：共享推理 actor 无 torch、子进程数值库单线程、战术扫描向量化、单树批量叶评估（`batch_eval`，virtual loss）。测试 195 项；新试训配置 configs/training/rtx3060-pilot-03.json（16 actor、inference_batch 32、批量叶 8）。只报告工程吞吐与正确性，不代表棋力晋级。
- 2026-10-04 评估并行化见 assignment1/EVAL_SPEED.md：配对评估派发到空闲 actor + 共享推理，不截断时聚合与顺序评估逐字段一致；实测 screen 12.9s、confirm 32.5s（原 75–587s）。
- 2026-10-04/05 PILOT-04 结果见 assignment1/PILOT_04_RESULTS.md：3600s 跑 2296 步、最终更新 1488，评估占比 69%→19.8%；4 晋级 2 回滚（保护生效）；发布 churn（550 次 live 发布）成为采样侧新瓶颈。下一步优化需用户授权。

## 工作要求

训练工程以 assignment1/TRAINING_IMPLEMENTATION_PLAN.md 为目标，历史审计见 assignment1/TRAINING_PREFLIGHT.md；当前启动依据与实测性能见 assignment1/TRAINING_GPU_REVIEW.md。不能将短程工程验收当作长期棋力验收；一般混合训练优先，课程优势待验证，复杂联赛及后台双循环淘汰不作为当前前置。

先读对应计划和当前源码，再改代码。独立复核结论；只把真实验证的范围标为通过。Tk 回归使用真实事件循环，但不代替用户全面人工验收。

作业/项目完成并经用户确认后，直接 commit + push 并核对远端状态（题面要求 tag 时一并创建并推送）；不要只留在本地工作区，也不要等用户额外提醒。

- 官方 PDF 和 ZIP 在仓库上一级 作业/。vendor/arena.py 与 random_ai.py 必须按原件保留。
- gomoku_ai.py 必须单文件独立可加载，只依赖标准库；N/K 不写死；返回两个非 bool Python int 的 tuple；输入棋盘只读；按传入墙钟预算工作。
- 提交版本必须保留题面要求的 Minimax + Alpha-Beta。学习模型的依赖、权重和评测环境许可尚未确认。
- baselines/b0 与 baselines/b1 为冻结证据，不覆盖；manifest 记录内容哈希。新的算法版本使用新目录/标识。
- 实验按实现和棋色分别计时；故障局进入分母；配对/重复开局不能冒充独立样本。旧 40 局日志存在重复种子和混合耗时口径，修正见报告。
- 新实验通过真实进程执行，不能静默降级成不可终止线程。保存种子、开局族、预算、源码哈希、逐手耗时和诊断。
- development 与 heldout 开局池按对称等价族隔离；已看过的保留集不能继续当下一轮调参的未知测试集。
- 不改动用户正在运行的旧 GUI，也不因磁盘代码更新而声称旧窗口已加载新版。需要新版时明确重新启动。

## 常用命令（仓库根目录）

```powershell
python -m unittest discover -s assignment1/tests -v
python -m assignment1.main --board 15 --win 5 --time 5.0 --mode hv
python -m assignment1.experiments.run_matches --opponent b0 --board 9 --win 4 --time 0.2 --games 12 --split heldout
python -m assignment1.records path/to/game.json
```

桌面 Tk 回归需 RUN_TK_TESTS=1。Windows 受限环境的 Tcl 初始化失败是运行环境问题，应使用可用桌面环境，不虚报通过或直接把 Tk 测试删掉。
