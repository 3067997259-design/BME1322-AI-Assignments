# Assignment 1：基础版与 R0 研究基线

- **训练启动复核：暂不启动正式训练。** 真实性能、阻塞复现和修复顺序见 [TRAINING_PREFLIGHT.md](TRAINING_PREFLIGHT.md)。

已实现 Minimax + Alpha-Beta、无网络 MCTS（随机/战术模拟）、Tkinter 三种模式、棋谱导出及独立进程评估。网络与训练子系统已有实现，但启动复核仍有阻塞，尚未开始正式训练。

- [基础计划](PLAN.md)：原始作业约束。
- [探究计划](RESEARCH_PLAN.md)：R0 到后续算法实验的范围。
- [训练启动前实施计划](TRAINING_IMPLEMENTATION_PLAN.md)：已确认的简单对手池、网络与 PUCT、评估回滚，以及 T0–T8 验收；当前仅为计划。
- [R0 验证记录](R0_RESULTS.md)：本轮证据、运行命令和局限。
- [报告](report.md)：区分旧版历史结果和 B1。
- [冻结基线](baselines/README.md)：B0 原版与 B1 修正版。

## 启动

从仓库根目录：

```powershell
python -m assignment1.main --board 15 --win 5 --time 5.0 --mode hv
```

模式：hh 人人、hv 人机、vv 机机。新局前可选择人类棋色和两方 AI；设置在本局开始时冻结。基础版仅使用 Python 标准库。Windows Python 3.13.5 已运行非 GUI 测试；本轮真实 Tk 验证使用 Codex 附带 Python 3.12 运行时。部分受限环境会使 Tcl/Tk 初始化失败，需在正常桌面环境使用带 Tk 的 Python，不能据此认定 GUI 代码未实现。

AI 菜单含当前基础搜索、随机、B0、一步战术和本地协议文件。新局/停止会清理当前 worker；每步结果约每 20ms 检查一次，立即获胜等快速决策不必等满 5 秒。

## 导出棋谱

点击“导出棋谱”，保存 JSON。可在中途、正常终局或主动停止后导出，记录 N/K、时限、双方身份/AI 文件哈希、每步坐标、耗时、搜索诊断及最终状态。导出当前局后再点新局；不会自动保存被替换的旧局。

```powershell
python -m assignment1.records path/to/game.json
```

命令会重新按规则落子，核对最终棋盘和胜负，输出 Replay OK；不只是确认 JSON 可读取。

## 验证

```powershell
python -m unittest discover -s assignment1/tests -v
# 具备正常桌面 Tcl/Tk 环境时另外执行：
$env:RUN_TK_TESTS='1'
python -m unittest assignment1.tests.test_gui -v
```

默认套件跳过 Tk 测试，进程测试仍使用真实 spawn。Tk 测试运行真实控件/事件循环与 worker，但不冒充用户逐项人工体验。

官方原件未改动：

```powershell
python assignment1/vendor/arena.py assignment1/gomoku_ai.py assignment1/random_ai.py --board 15 --win 5 --time 1.0 --games 2 --quiet
```

## 无网络 MCTS

现可在 GUI 选择「MCTS 战术模拟」或「MCTS 随机模拟」。代码、预算行为和实测局限见 [MCTS.md](MCTS.md)；后续训练建议见 [TRAINING_DISCUSSION.md](TRAINING_DISCUSSION.md)。当前短预算开发对照中两种 UCT 均弱于 B1，课程默认仍保留 Alpha-Beta。

## 可复现的 R0 对照

```powershell
python -m assignment1.experiments.run_matches --opponent b0 --board 9 --win 4 --time 0.2 --games 12 --split heldout
python -m assignment1.experiments.run_matches --opponent b0 --board 15 --win 5 --time 0.2 --games 12 --split heldout
python -m assignment1.experiments.run_matches --opponent tactical --board 9 --win 4 --time 0.2 --games 4
python -m assignment1.experiments.tactics assignment1/baselines/b1/gomoku_ai.py
python -m assignment1.experiments.audit_legacy
```

- 默认 A 为冻结的 B1；对手可选 b0/b1/random/tactical/self/mcts/mcts-random；也可用 --ai-a/--ai-b 指定路径。
- 局数须为正偶数。同一开局交换先后手，两局共用该对的种子；不同对的种子不同。
- development/heldout 各 6 个开局族，去除旋转/镜像重复且两集不重叠。超过 12 局会循环这 6 个开局族；日志明确记录独立开局族数量。R0 已读取 heldout 结果，后续调参须另建新的保留开局池，不能反复针对它优化。
- 新日志写入 experiments/results/r0/，使用唯一时间戳，保留原始历史日志不覆盖。
- 每方分别统计胜负和、故障、调用数、平均/p95/最大耗时、完成深度；故障局仍进入分母。日志包含全棋谱、逐次调用、AI 与运行代码哈希。
- 墙钟预算下搜索深度受负载影响，不保证每次棋谱逐字相同。配对开局有相关性，日志中的 Wilson 区间仅作描述，不作为独立样本显著性检验。

旧版空盘 40 局实验不能与新配对开局结果混为一个表。B1 的课程规模默认 5 秒空盘正式实验，仍需在最终提交前单独补齐。
