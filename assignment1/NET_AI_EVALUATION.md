# 网络 AI 的单循环口径评测（2026-10-11）

对象：`net_ai/gomoku_ai.py`（权重 = pilot-10 u4022，sha256 `c4051c91…`）。
口径：`run_matches` 竞技协议，15×5，每步 **1.0 s**，配对开局（每开局交换黑白），8 局/对手，
development 开局池，`--init-timeout 30`。

## 结果

| 对手 | 网络胜率 | 战绩 | 执黑 | 执白 | 平均每手 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **b1**（课程标准库 Alpha-Beta） | **0.25** | 2 胜 6 负 | 2-2 | **0 胜 4 负** | 0.86 s |
| b0（旧基线） | **0.75** | 6 胜 2 负 | 4-0 | 2-2 | 0.71 s |
| tactical（一步战术） | **0.875** | 7 胜 1 负 | 4-0 | 3-1 | 0.71 s |
| random | **1.00** | 8 胜 0 负 | 4-0 | 4-0 | 0.70 s |

全部 8/8 局完成、**0 故障**；每手耗时 0.70–0.86 s，在 1 s 预算内。

**读法**：网络的档次是 `random < tactical < b0 < 网络 < b1`。它能稳定压过 b0 及以下，
但**打不过课程的标准库 Alpha-Beta**；而且短板依旧在执白（对 b1 执白 0 胜 4 负）。

## 必须知道的环境约束：5 秒初始化预算下 torch AI 进不去

第一次评测对 4 个对手**全部 8/8 fault**，故障明细是 `initialization: AI 初始化超时`。
实测本机各阶段耗时（3 次采样）：

| 阶段 | 耗时 |
| --- | ---: |
| **`import torch`** | **4.63–5.06 s** |
| AI 模块导入（本身） | 0.02 s |
| 构造 `GomokuAI`（torch.load + 建网 + 预热） | ~1.0 s |
| **合计** | **5.6–6.2 s** |

而 `ai_runner.AIWorker` 的默认 `init_timeout_s=5.0` —— **仅 import torch 就贴到上限**。

- 本次给 `experiments/run_matches.py` 加了 `--init-timeout`（默认 30 s）并透传，**没有改 `ai_runner` 的全局默认**（避免影响 GUI 既有行为）。
- **结论**：评测方若给 ≥10 s 的初始化预算，网络可以进单循环；若也是 5 s，则**无论网络多强都进不去**，只能派标准库版本。这是当前唯一挡在"网络进单循环"前面的硬门槛。

## 选型建议

1. **主提交仍应是标准库 Alpha-Beta**（`assignment1/gomoku_ai.py`）：同一协议下它 6-2 赢网络。
2. 网络作为**研究产物**保留（`net_ai/` 可直接被竞技协议加载，已验收）；若评测环境放宽初始化预算，
   它可以作为第二个候选，但目前只到"能压过 b0"的档次。
3. 想继续提升网络棋力，性价比最高的仍是"用 64ch 配方继续加步数"（PILOT_07 已证 u2801→u5000 在
   512 模拟下有 +0.14），而不是换大网络（PILOT_09/10 已证等墙钟口径下亏）。

## 复现命令

```powershell
python -m assignment1.experiments.run_matches --ai-a assignment1/net_ai/gomoku_ai.py `
  --opponent b1 --board 15 --win 5 --time 1.0 --games 8 --split development `
  --init-timeout 30 --output-dir assignment1/experiments/results/net-ai-roundrobin2
```

证据：`experiments/results/net-ai-roundrobin2/*.json`（4 份，含逐局棋谱与逐手耗时）；
失败的首轮（全故障）留在 `experiments/results/net-ai-roundrobin/`，作为"5 秒预算不可行"的证据。
