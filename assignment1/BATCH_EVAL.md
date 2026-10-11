# 采样速度工程与批量叶评估

日期：2026-10-04。范围：解决训练采样过慢的问题。**棋力未验收**：本文只报告工程吞吐、
正确性测试与配置差异，不把短程吞吐当作长期棋力证据。

## 1. 问题与瓶颈

复核文档中的 71 局面/s 只覆盖 15×15 单规则、且未包含学习更新与模型发布。实际训练还
遇到三类额外问题：

1. Windows spawn 子进程重跑主模块/导入链会加载 torch：每个 actor 约多 300MB 提交内存和
   约 5 秒启动时间；8 actor 在内存紧张时直接以 `WinError 1455`（页面文件不足）失败。
2. actor 的 numpy/OpenBLAS 默认按全部逻辑核建线程池，多进程下提交内存更高、上下文切换更多。
3. 每步搜索的战术扫描 `winning_actions` 对每个空点做 Python 级四方向胜负检查，中盘一次
   32 模拟搜索约 57ms 花在这里，是隐藏的 CPU 大头；网络往返反而被它放大。

## 2. 改动

| 文件 | 改动 |
| --- | --- |
| `training/actors.py` | 共享推理 actor 不再导入 torch；批量搜索参数透传；`ActorContext.adapter` 走无 torch 的 `adapter` 模块 |
| `training/inference_server.py` | 顶层不再导入 evaluator/torch；单请求支持多状态（`states`），按总状态数限制 batch 与 Graph bucket；actor 侧 `evaluate_batch` 一次往返 |
| `training/evaluator.py` | `evaluate_state` 委托 `evaluate_batch`；批量逐项缓存、只对未命中做前向 |
| `training/adapter.py` | 新增 `SearchAdapter.evaluate_batch`（评估器无批量接口时逐项兜底） |
| `training/puct.py` | 抽出 `_Searcher`（推导/展开/回传）；新增批量叶收集：virtual loss 标记→批量前向→撤销标记→回传；异常/超时在 `finally` 中保证撤销 |
| `training/tactics.py` | `winning_actions` 向量化：某空点获胜 ⇔ 存在含该点的 K 窗口、其余 K-1 点均为该方；用位移掩码 AND 实现，与逐点参考实现精确等价 |
| `training/config.py`、`coordinator.py` | 放开 `batch_eval` 并新增 `batch_eval_leaves`（1–64，默认 8）；spawn 前把 `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS` 默认设为 1 |
| `experiments/tune_training_speed.py` | 新增调速工具：真实 Coordinator 迭代、分别计时采集/检查点、支持 actor 数/批量叶/等待/发布间隔 |
| `configs/training/rtx3060-pilot-03.json` | 生产试训配置，见 §5 |

## 3. 批量叶语义与边界

- 每批从根收集至多 `batch_eval_leaves` 个叶子；收集期间选中边计数 `NV+1`、Q 估计减
  `virtual_loss`（默认 1.0），防止同一路径被重复选中。未展开叶子合并为一次
  `evaluate_batch`；终局叶子不进入网络。之后按序撤销 `NV` 再回传真实值。
- `batch_leaves=1` 时节点选择与单叶模式在相同 rng/评估器下**逐位等价**（测试覆盖
  `test_batch_leaves_one_matches_single`）。
- `batch_leaves>1` 会改变探索路径：批次内叶子在互相看不到真实估值的情况下被选中。
  因此默认值保守（8），16 更快但偏置更大；`π` 仍来自根访问计数，不是伪造标签。
- 任何 `_Deadline`/异常路径都必须撤销已应用的虚拟损失；`test_batch_deadline_discards_partial_batch`
  覆盖超时丢弃。批量模式不适用于 `b1-stage`（`b1_evaluation.py` 未启用该参数）。

## 4. 验证与实测

自动化测试：`python -m unittest discover -s assignment1/tests` 共 **195 项通过、5 项 Tk 跳过**
（新增 7 项战术等价测试、6 项批量叶/配置测试、远程批量协议与真实评估批量测试）。

纯搜索微基准（40 手中盘、32 模拟、CPU 树操作）：

| 配置 | 单次搜索 |
| --- | ---: |
| 战术开启，向量化前 | 64.4 ms |
| 战术开启，向量化后 | 22.4 ms |
| 战术关闭（对照） | ~7 ms |

采样吞吐（空载机器、15×15 K=5、32 模拟、每轮 16 局取 `positions_per_collect_s`）：

| 配置 | 三轮局面/s |
| --- | --- |
| 8 actor，单叶（修复前基线） | 22.8（有外部负载） |
| 8 actor，单叶 | 40.8 / 41.4 |
| 12 actor，单叶 | 50.0 / 50.4 / 53.3 |
| 16 actor，单叶 | 60.3 / 58.7 / 60.0 |
| 16 actor，批量 8（战术优化前） | 66.3 / 77.3 |
| 16 actor，批量 8 | 110.0 / 160.9 / 134.1 |
| 16 actor，批量 4 | 129.2 / 161.9 / 133.2 |
| 16 actor，批量 16 | 143.9 / 157.5 / 160.7 |
| 12 actor，批量 8 | 109.3 / 127.6 / 111.4 |

端到端真实 CLI（`rtx3060-pilot-03`，混合 5×3/9×4/15×5、self/history/B1、学习与发布全包含）：
25 次更新 34.5s、恢复续跑 15 次更新 25.7s，共 80 局零故障零截断；迭代稳态约 67–90 局面/s。
原始证据：`experiments/results/training-speed/20261004-clean3-*`、`20261004-batch-sanity2`、
`20261004-b4-16a`、`20261004-b16-16a`、`20261004-b8-12a`（含 `summary.json` 与同级 `.log`）、
`runs/rtx3060-pilot-03-smoke/`。

与 `rtx3060-pilot-02` 的差异仅：`max_actors 8→16`、`inference_batch 8→32`、
`games_per_iteration 8→16`、`batch_eval true`、`batch_eval_leaves 8`、名称/种子。
其余（发布间隔 1、版本滞后 4、评估每 200 次更新）保持不变。

## 5. 启动与注意事项

```powershell
& 'C:\Users\86130\Anaconda3.0\python.exe' -m assignment1.training.cli train `
  --config assignment1/configs/training/rtx3060-pilot-03.json `
  --run-dir assignment1/runs/rtx3060-pilot-03-01
```

- 首次目录必须用新名字；继续同一实验用 `--resume <run-dir> --max-updates N`。
- 运行环境需要 C 盘有足够空间：页面文件在被占满时会导致 torch/OpenBLAS 分配失败；
  若 C 盘紧张，可把 `TEMP/TMP/CUDA_CACHE_PATH` 指向其他盘后再启动。
- 每个新 live 版本会在推理进程重新捕获 Graph（1…32 的状态桶）；发布越频繁，churn 越大。
  当前配置保持 `publish_interval=1`、`max_version_lag=4` 不变，未做语义改动。
- 尚未验收：批量叶对长期棋力的影响、16 叶以上的稳定性、评估阶段在共享推理上的并行化。
