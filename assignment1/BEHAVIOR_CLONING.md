# B1 教师与行为克隆

当前仍采用一个共享策略/价值网络，按 5×5 K=3、9×9 K=4、15×15 K=5 的 20/30/50 比例混合训练，没有启用课程或多专家。本阶段是新建的 B1 监督热身实验，不覆盖第二轮自对弈的 800/1000 步模型。

后续已新增独立的 [B1 对练阶段](B1_OPPONENT_STAGE.md)：先只与 B1 对练，混入教师策略样本并过滤固定验证位置。下文普通 train 的自对弈接续命令保留为原路径；当前试验使用 b1-stage，新阶段更新号从 0 开始。

## 实现与区别

原热身入口已有 B1 one-hot 策略标签，但第一批少量对局就会被反复训练到全部热身步数用尽。现将旧入口每次更新数限制为与新采样量相称，并随机化首手。正式教师实验使用新 `teacher` CLI，独立构建冻结数据集与验证集。

1. 每种规则生成同等数量的 B1 对 B1 教学对局。包含空棋盘，以及 1/2/4 手合法随机前缀；前缀不作为教师标签。之后双方都由真实 B1 落子，标签是其实际选择的动作，不把随机探索标记成最优动作。
2. 开局按 D4 对称家族固定分到 train/validation；每个分区内按行棋方视角的 D4 局面家族去重。训练分区中与验证局面等价的条目剔除，防止中后盘转置造成泄漏。
3. B1 动作 one-hot 用合法掩码交叉熵训练策略；不生成价值 z。每个 batch 按 20/30/50 选择规则，随机施加 D4，并同步变换状态、策略和动作。
4. 保存固定验证集各规则的交叉熵、Top-1/Top-3 教师动作一致率。它是开发验证集，不是盲测棋力集；B1 可能有多个等价好动作，完全一致率不是唯一正确动作率。
5. 价值头参数在 BC 中保持不变并逐项核验；共享骨干会变化，因此价值输出并非保持不变。之后通过真实终局结果学习价值。
6. 完成后保存 `behavior_cloning_seed` 恢复起点，并安排后续自对弈评估。这个标签不代表棋力晋级，不放入已晋级历史池。开发验证集不进入 replay；此配置自对弈阶段不继续混入教师样本。

教师源代码哈希、种子、分区/去重统计、分片哈希在 `teacher-dataset/manifest.json`。`TEACHER_REPORT.json` 保存学习前后指标。每 25 次 BC 更新保存恢复快照；数据集冻结后，恢复校验教师和数据内容哈希，不重新抽验证集。采集阶段预算不够时显式标记未完成，下一次 teacher 恢复重新采集，不拿半份数据直接进入自对弈。BC 未完成时普通 train CLI 拒绝跳过阶段。

## 使用

使用本机 CUDA 解释器，在仓库根目录运行：

```powershell
& 'C:\Users\86130\Anaconda3.0\python.exe' -m assignment1.training.cli teacher --config assignment1/configs/training/b1-behavior-cloning.json --teacher-games 30 --run-dir assignment1/runs/b1-teacher-01 --max-seconds 600
```

这是每条规则 30 局、共 90 局；200 次 BC 更新。`ready_for_selfplay` 仅表示阶段完整，不是棋力达标。中断后仍用 teacher 恢复：

```powershell
& 'C:\Users\86130\Anaconda3.0\python.exe' -m assignment1.training.cli teacher --resume assignment1/runs/b1-teacher-01 --max-seconds 600
```

热身完成后进入网络 PUCT 自对弈：

```powershell
& 'C:\Users\86130\Anaconda3.0\python.exe' -m assignment1.training.cli train --resume assignment1/runs/b1-teacher-01 --max-updates 1200 --max-seconds 1800
```

1200 是累计更新数，含前 200 次 BC；学习率为 0.001，batch=64。对手仍为 self/history/B1=70/20/10，replay self/matchup=90/10；历史池为空时转 self。网络结构、PUCT 每步 32 次模拟和共享 CUDA Graph 推理沿用现有实现。未做 BC 与冷启动的控制变量棋力结论。

## 验证与限制

152 项测试：147 通过、5 项 Tk 跳过。新增覆盖 D4 标签同步、跨分区等价局面剔除、BC 中断恢复时数据集不变、价值头参数不变、热身后自对弈更新和验证数据不进入 replay。最终实机证据在 `experiments/results/b1-cloning-preflight/`。

不因一次 5×5 波动直接改为多专家。若 B1 热身后仍出现跨棋盘干扰，先在固定教师验证和固定战术集上确认；再比较共享骨干加分规则策略头或独立专家，分别报告参数量、计算预算和各规则表现。

## 本轮真实结果

最终验收目录：`runs/b1-cloning-final-acceptance`。90 局真实 B1 教学对局，原始 722 条标签；D4 去重与跨分区排除后 train=583、validation=130，剔除 2 条跨分区等价训练局面。200 次 BC 更新后的固定开发验证结果：

| 规则 | 验证局面 | CE 前→后 | Top-1 前→后 | Top-3 后 |
| --- | ---: | --- | --- | ---: |
| 5×5 K=3 | 17 | 3.163→1.120 | 5.9%→64.7% | 94.1% |
| 9×9 K=4 | 56 | 4.433→1.877 | 0%→35.7% | 75.0% |
| 15×15 K=5 | 57 | 5.530→1.685 | 0%→38.6% | 80.7% |

价值头参数逐项相等。教师起点为 `ckpt-0000200-9d02fac6-28d7dff0`；随后实跑恢复、自对弈 4 次更新至 `ckpt-0000204-8ff83141-96eda0ec`，退出码 0，约 25.47 秒。没有启动长程训练。当前开发验证集很小，邻近局面仍可能相关；这些是模仿指标，不是独立对弈胜率，不能据此判定比冷启动或多专家更好。
