# 启动复核与 RTX 3060 Laptop 性能诊断

日期：2026-09-30。结论：允许开始有预算的研究训练；不代表已有棋力提升或长期稳定性证据。

## 修复复验

原审计的 8 个反例独立重跑均不再复现，见 `experiments/results/preflight-final/audit.json`。晋级筛查、配对统计、模型别名、来源混合、live 发布、显式恢复、空 replay 回滚、失败分片隔离均通过。

本轮额外修复：

- 恢复 replay 时从真实分片补齐来源计数，否则 checkpoint 索引恢复后无法采样。
- 回滚时补回已被容量淘汰的 accepted 分片，并验证能再次采样。
- 小棋盘开局按实际 D4 家族数返回，不重复凑满请求数量。5×5 单手开局最多 6 个独立家族；这仍限制统计效力，后续需多手开局。
- live 指针使用原子写入，显式恢复保留更新号及模型哈希；worker 部分启动失败也进入清理。

## 为什么 GPU 曾经更慢

网络只有 64 通道、4 个残差块；每棵 PUCT 树按叶子串行请求。多次很小的前向会重复承担 Python/CUDA 算子调度、同步与跨进程通信开销。GPU 对这种调用方式并没有天然吞吐优势。

同网络、FP32、单线程 CPU、预热后 60 次测量的中位数，单位 ms：

| batch | CPU 前向 | CUDA 普通前向，输入在显存 | CUDA 普通前向含往返 | CUDA Graph 含往返 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 2.309 | 1.765 | 2.070 | 0.294 |
| 4 | 6.823 | 1.696 | 1.796 | 0.333 |
| 8 | 12.508 | 1.737 | 1.780 | 0.429 |
| 32 | 48.048 | 1.630 | 1.707 | 1.045 |

batch=1 的 Graph 显存内前向为 0.255 ms，明显低于普通前向 1.765 ms，且本次输出误差为 0。输入不离开显存仍有明显差距，说明逐算子调度及执行间隙是重要瓶颈，不能仅归咎于 PCIe 传输。不同测量分开进行，不能把中位数差值当作精确的耗时分解；没有声称已用硬件 profiler 归因每一个 kernel。

复现：`python -m assignment1.experiments.diagnose_inference_cost`。原始值见 `experiments/results/preflight-second-review/inference-cost.json`。实现遵循 [PyTorch 2.9 CUDA Graph 文档](https://docs.pytorch.org/docs/2.9/notes/cuda.html#cuda-graphs) 的静态缓冲区、侧流预热与持久输出约束。

## 实际整局采样

同冻结初始化、15×15 K=5、每步 32 次模拟、8 局 self-play；计时包含完整搜索、推理、通信和收集，启动另外报告。

| 配置 | 采样局面/s | 完成模拟/s | 采样耗时/s | 启动/s |
| --- | ---: | ---: | ---: | ---: |
| CPU 本地，4 actor | 33.60 | 1075 | 16.01 | 7.32 |
| CUDA 各 actor 本地，4 actor | 24.79 | 793 | 22.02 | 6.62 |
| CUDA 共享，4 actor，零等待 | 16.16 | 517 | 31.19 | 9.42 |
| CUDA 共享，8 actor，零等待 | 20.37 | 652 | 24.99 | 16.91 |
| CUDA Graph 共享，4 actor | 39.75 | 1272 | 13.76 | 9.63 |
| CUDA Graph 共享，8 actor，默认 cuDNN TF32 | 59.09 | 1891 | 8.24 | 16.45 |
| CUDA Graph 共享，8 actor，最终关闭 TF32 | **71.47** | **2287** | **7.71** | 15.61 |

每项均完成 8 局、零故障，棋谱重新落子验证终局。最终 Graph 8 actor 的推理平均 batch=3.24，最高 8，4 个图捕获，PyTorch 峰值已分配张量显存约 48.19 MiB（不包含 CUDA context、保留内存或 learner，不能当整程序显存占用）。

最终一次约 2.13× 是本轮相对 CPU 4 actor 的采样吞吐比；这是短期单次对照，actor 数改变随机流分配，浮点差异也可能改变棋谱，不能宣称相同轨迹或稳定加速倍数。无梯度更新的采样 benchmark 不等于完整训练吞吐。原先等待 2 ms 的版本更慢，其证据也保留在 `actor-eager.json`。

## 工程实现

`training/inference_server.py`：CPU actor 保留串行树搜索，独立 spawn 推理进程合并不同 actor 的请求；同内容哈希才能合批，不混用历史模型权重。CUDA Graph 按模型哈希和 1/2/4/8 等 batch 桶隔离，最多缓存 16 个图；GroupNorm 不跨样本，填充行不影响有效行。模型张量为 FP32，没有改变 PUCT 或启用 AMP。首次对照沿用 cuDNN 默认 TF32；追加不同 batch 测试发现约 0.0007 的差异，确定由 TF32/算法选择造成，最终 Graph 推理关闭 TF32（不更改 learner），再次测试和整局测量。相同 batch 的 Graph 与普通前向一致；关闭 TF32 后填充 batch 对照通过严格容差。Graph 捕获首次成本包含在整局测量内。

请求和响应有编号、容量和超时；过期响应不进入下一次搜索；全局预算传给请求，停止时清理 actor 和推理进程。`search.batch_eval=true` 仍拒绝：单棵树的多叶并行与跨 actor 合批是不同功能。

默认配置仍使用 local；推荐试训配置显式开启 `inference_mode=shared`、`inference_cuda_graphs=true`、8 actor、零合批等待。CUDA 不可用会报错，不静默转 CPU。关闭这两个选项并设 `actor_device=cpu,max_actors=4` 可回到已经验证的备选方案。

## 启动配置及边界

使用已有 `C:\Users\86130\Anaconda3.0\python.exe`：Python 3.13.5、torch 2.9.1+cu126、NumPy 2.4.2，RTX 3060 Laptop 6 GB。独立 `.venv-training` 仍是 torch 2.6.0+cpu，不要用它启动本配置。本轮没有重新安装依赖。

仓库根目录启动：

```powershell
& 'C:\Users\86130\Anaconda3.0\python.exe' -m assignment1.training.cli train --config assignment1/configs/training/rtx3060-pilot.json --run-dir assignment1/runs/rtx3060-pilot-01
```

该配置混合 5×5/9×9/15×15，self/history/B1=0.7/0.2/0.1，最多 100 次更新或 1800 秒，每 25 次更新评估，不启用课程或联赛。首次目录请使用新名字。检查 `events.jsonl` 的 samples、inference、screening、confirm_decision 和 finalized；故障或评估异常不要解释成棋力下降。

继续同一实验（更新上限是累计数）：

```powershell
& 'C:\Users\86130\Anaconda3.0\python.exe' -m assignment1.training.cli train --resume assignment1/runs/rtx3060-pilot-01 --max-updates 200 --max-seconds 1800
```

评估目前在主进程串行执行，未使用共享 Graph 服务，仍可能成为后续瓶颈；每次运行有全局时间上限。未验收长期真实棋力晋级/回滚、课程优势和后台淘汰。本轮只执行短程验收，不自动启动上述 30 分钟试训。

## 最终回归结果

全量 unittest：143 项，138 通过、5 项 Tk 跳过；CUDA 实机测试包括真实 spawn 合批、不同模型/别名隔离、填充 batch 3/1/4 与 eager 数值对照、超时和关停。证据为 `experiments/results/preflight-second-review/final-tests.txt`。

GPU learner + CPU 4 actor 在 15×15 上实际完成 4→8 更新；GPU learner + Graph 8 actor 同样完成 4→8 更新，均零采样故障，保存和恢复成功。此处没有触发正式的棋力晋级批次。完整事件已复制到证据目录。

最终关闭 TF32 的 `rtx3060-pilot.json` 已实际混合采样并完成 4→8 次更新：首次 24.00 秒，恢复运行 28.22 秒；全部采样零故障。见 `mixed-train.txt`、`mixed-resume.txt`、`mixed-acceptance.json`，不把实际未抽中的对手类别算作已覆盖。
