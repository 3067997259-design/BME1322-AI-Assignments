# R1：无神经网络 MCTS

2026-09-29。已实现并接入 GUI、独立进程与评估；没有实现神经网络或训练。课程提交入口 gomoku_ai.py 仍为 B1 Alpha-Beta。

## 实现入口

- [mcts_ai.py](mcts_ai.py)：单文件、仅标准库，GomokuAI 协议；默认战术模拟 UCT。
- [mcts_random_ai.py](mcts_random_ai.py)：纯随机模拟研究适配器，需要同目录 mcts_ai.py。
- GUI 下拉框新增「MCTS 战术模拟」「MCTS 随机模拟」。
- [run_r1.py](experiments/run_r1.py)：固定次数与固定时间分别记录。
- [test_mcts.py](tests/test_mcts.py)：算法统计、规则、预算、残局、真实 worker 验证。
- [训练讨论](TRAINING_DISCUSSION.md)：共享网络、课程学习、B1 热身、历史对手池建议，尚未实施。

算法源码 SHA-256：
`8a308446d9a212c70502390acf3569560249e73cd85661bb8efbcbd0c36606aa`

## 搜索行为

每次落子重新建树。节点的 side 表示此局面即将行动方；非根节点 W/Q 以进入该节点的落子者为视角，回传按胜者颜色转换符号。在每一层选择时，各子边均处于父节点行动者视角，双方都会选择有利于自己的分支。

UCT = Q + sqrt(2) × sqrt(log(parent.N)/child.N)。未尝试动作随机扩展，不删除远处合法点；rollout 在临时棋盘执行到真实终局。根节点按完成模拟的访问次数选择最终落点，随机打破平局。胜/和/负收益为 +1/0/-1。

随机版本全程随机 rollout，不使用根节点战术守卫。战术版本在根节点以及 rollout 每一步扫描立即取胜/防守，其他动作随机。这是两个完整配置的比较；由于根守卫也不同，不能将其差异全部归因于 rollout。多胜点无法同时阻挡时仍返回合法点，不伪称可防守成功。

默认使用传入时间的 90%，检查覆盖树遍历、rollout 和战术扫描；未完成模拟不回传，保留合法回退。最多 20,000 个树节点，达到上限后结束搜索并选择现有最佳访问数。无候选剪枝、截断估值、树复用或置换表。每步记录完成模拟数、节点量、根合法/扩展/已访问数以及前 16 个根分支，便于查性能瓶颈；前 16 个诊断不是完整训练分布。

固定次数 API：

```python
from assignment1.mcts_ai import GomokuAI
ai = GomokuAI(1, 5, 3, rollout_policy="random", seed=17)
move = ai.search(board, simulations=4096)
```

固定次数不设置墙钟截止，用于复现；课程/GUI 调用 get_move 则始终按墙钟预算。战术守卫直接返回时可能完成 0 次模拟，日志会明确记录。

## 验证结果

- 69 项测试中 64 项非 GUI 测试通过，5 项 GUI 测试默认跳过。
- 桌面 Python 单独运行 5 项真实 Tk 测试，全部通过，其中新增两种 MCTS 机机对局、导出与重放。
- 覆盖黑白回传符号、双方选择方向、固定种子/次数复现、根访问守恒、未完成模拟不回传、和棋零收益、限时、节点上限及私有棋盘。
- 与现有规则引擎对照随机棋盘的终局判断；在已穷举证明的教学残局，两种颜色的纯随机 UCT 固定 1,800 次均找到正确落点。
- 教师原版裁判 9×9 K=4、0.2 秒、交换先后手 2 局：战术 UCT 对随机 2 胜。见 [原始输出](experiments/results/r1/final/official-9x4.txt)。该小样本只验证接口与基本对局。

## 固定次数实验

10 个已知开发战术夹具，3 个固定种子（7/17/29），每个配置 30 次，共 180 次调用。结果见 [fixed-count.json](experiments/results/r1/final/fixed-count.json)。

| 配置 | 64 次预算 | 512 次预算 | 4096 次预算 |
| --- | ---: | ---: | ---: |
| 随机 UCT | 2/30 | 9/30 | 13/30 |
| 战术 UCT | 30/30 | 30/30 | 30/30 |

**战术版本全部由根节点一步守卫直接解决，实际模拟次数均为 0。** 因而这组满分只验证战术守卫，不能用来宣称其 rollout 或树搜索已经收敛。随机 UCT 随预算总体改善，但这些局面和种子很少，不能外推一般收敛速度。

## 同时间 B1 对照

使用冻结 B1，全部为开发集；同一开局交换颜色，每组 4 局使用 2 个开局族，每组 2 局使用 1 个开局族。没有使用已经查看过的 R0 heldout 作为“新保留集”。

| N/K | 每步预算 | 随机 UCT 对 B1 | 战术 UCT 对 B1 |
| --- | ---: | --- | --- |
| 9/4 | 0.2 秒 | 0 胜 4 负 | 0 胜 4 负 |
| 15/5 | 0.2 秒 | 0 胜 4 负 | 0 胜 4 负 |
| 15/5 | 1 秒 | 0 胜 2 负 | 0 胜 2 负 |

共 20 局均无故障，逐手重放与汇总重算一致。原始日志见 [随机版本](experiments/results/r1/final/random/) 与 [战术版本](experiments/results/r1/final/tactical/)，包含双方源码哈希、完整对局、计时和模拟诊断。

在 15×15 的 0.2 秒对局中，排除守卫直接返回的着法：
- 随机 UCT 每步完成 381–521 次模拟，覆盖根合法动作，但大多数分支只有很少样本。
- 战术 UCT 每步仅 3–5 次，根节点只访问 3–5 个合法点，而当时有 217–223 个空位。
- 1 秒时战术 UCT 也只有 20–30 次。扫描所有空位并模拟到终局的代价很大。
- 9×9 的战术模拟为 43–56 次，仍不能覆盖该批局面所有根动作。

这版程序是可复现的朴素对照，**目前不应替换 B1 作为更强对手或训练教师**。20 局开发样本不足以给出通用棋力排名，但显示当前短预算下的明显劣势。

后续可单独研究增量维护胜点、渐进扩展、合理先验或截断评价；每项会改变搜索信息/偏差，应分别做消融。策略网络可能帮助优先搜索有价值的位置，价值网络可能减少长 rollout，但 GPU/CPU 推理开销必须实测，不能保证加网络即变强。

## 复现

从仓库根目录：

```powershell
python -m assignment1.main
python -m unittest assignment1.tests.test_mcts -v
python -m assignment1.experiments.run_matches --ai-a assignment1/mcts_ai.py --opponent b1 --board 15 --win 5 --time 0.2 --games 4 --output-dir assignment1/experiments/results/r1/repeat
python -m assignment1.experiments.run_r1 --output-dir assignment1/experiments/results/r1/new-run
```

run_r1 不覆盖已有 fixed-count.json；重复实验需选新目录。墙钟搜索受运行负载影响，固定种子也不保证相同着法；固定次数研究则可重复节点统计。

R1 根目录另外保留了首次排错的 fixed-count.json 和 8 局对照，其后为修正节点上限的停止行为中断。这些初步日志不混入上表；正式证据仅使用 final/ 下的最终源码运行结果。完整 5 秒比赛规模评估、全面人工 GUI 验收和网络训练仍未完成。
