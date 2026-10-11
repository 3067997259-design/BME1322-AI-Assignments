# 上云准备评估（云 GPU 训练环境）

日期：2026-10-08。范围：本地只读盘点 + 阻塞项识别，随后在魔搭 PAI-DSW 免费 GPU 实例上完成环境验收与冒烟。选型结论与实际验收见第 7 节。

**当前状态：环境已验收通过，可以进入有预算试训。** 首次试训配置与 actor 数待 `cloud-benchmark-01.json` 的实测数字确定，见第 8 节。

## 1. 仓库现状（实测）

| 项 | 实测值 |
| --- | --- |
| 总体积 / 文件数 | 4741.9 MB / 48120 |
| `assignment1` | 4741.9 MB / 48120（占全部） |
| `assignment1/.venv-training` | 1301.4 MB / 20691（已被 gitignore） |
| `assignment1/runs` | 2977.1 MB / 26103（已被 gitignore） |
| `assignment1/experiments` | 461.7 MB / 1150 |
| 纯源码体积（无 runs/.venv/`__pycache__`/training-speed） | 7.8 MB / 314 文件 |

Git 状态：分支 `main`，远端 `origin` = `github.com/3067997259-design/BME1322-AI-Assignments`，仅 2 个提交、标签 `assignment-zero`。**已跟踪文件只有 2 个**；`assignment1/` 整体未提交（1201 个待加入条目）。

`git add -A` 的实际载荷为 **462.4 MB / 1201 文件**，其中 969 个来自 `experiments/results/training-speed/`，含 **280 个 `.pt` 检查点**（约 455 MB）。没有任何单文件超过 10 MB，所以不会被 GitHub 硬限制挡住，但它属于不该入库的训练产物。

`.gitignore` 已正确排除 `runs/` 与 `.venv-training/`。

## 2. 云训练的阻塞项（按优先级）

### B1 —— 上传的 venv 是 CPU 版，不能用于云 GPU（已消解）

`.venv-training` 实测为 `torch 2.6.0+cpu`、`torch.cuda.is_available() == False`。按 `requirements-training.txt` 自己的说明，它只是 CPU 联调环境，**明确写着不要用它启动 GPU 配置**。

本机真正的 GPU 环境是主机的 Anaconda：

```powershell
& 'C:\Users\86130\Anaconda3.0\python.exe' -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
# 2.9.1+cu126 12.6 True   RTX 3060 Laptop 6 GiB，驱动 566.07
```

它在仓库外，因此不会被 `git push` 带走。**实际采用的解法不是重建本机环境，而是直接用云端镜像自带的 Python 3.12 + torch 2.13.0+cu130**（见第 7 节），所以本条不再构成阻塞。`.venv-training` 不上传，也不在云端创建 venv——若确需 venv，必须加 `--system-site-packages`，否则 pip 会另装一个 torch 覆盖镜像自带版本，`cuda.is_available()` 会变 False。

### B2 —— 云端必须用 Linux spawn 语义重新验收（已完成）

训练用真实 spawn 子进程，没有静默降级成线程：`training/actors.py:387`、`training/inference_server.py:305`、`ai_runner.py:113` 均为 `mp.get_context("spawn")`。Windows 与 Linux 的 spawn 导入链、共享推理的 IPC/句柄回收行为不同，需在目标机重跑验收，不能沿用本机结论。

云端已完成：`verify_cloud_env.py` 的 spawn 握手通过；全量 unittest **200 项通过 / 5 项 Tk 跳过**，其中 `test_real_coordinator_shared_collection`、`test_real_pair_eval_with_batch_eval`、`test_shared_actor_import_graph_is_torch_free` 都是真 spawn 进程下跑过的；`a10-pilot-01` 整轮 3600 s 的共享推理零故障。

### B3 —— CUDA Graph 与设备绑定，换卡需重新测量（已完成）

`inference_server.py` 硬编码 `torch.zeros(batch, 5, 15, 15, device="cuda")`（第 29 行），并在第 83 行强制校验 `(5, 15, 15)`——混合棋盘是靠补齐到 15×15 统一编码的。Graph 捕获按模型哈希与桶缓存，`TRAINING_GPU_REVIEW.md` 的收益全部来自 RTX 3060 Laptop 6 GiB 单一设备。

目标卡确认为 **A10（约 23.8 GB）**。实测：`cuda_graphs` 正常捕获与回放，`peak_allocated_mib` 仅 110 MB（本机 3060 时代是 48 MiB），显存压力不存在；**但发现 2,677 次重捕获**，机制与后果见第 8 节。RTX 3060 的具体倍数结论未平移，也不需要平移——A10 上的数字已单独实测（第 8 节基准表）。

### B4 —— 检查点用 pickle，torch 版本变化可能加载失败（本方案内不触发）

`checkpoints.py:194,202` 与 `evaluator.py:82` 使用 `torch.load(..., weights_only=False)`，即 pickle 反序列化 Python 对象，不是纯 state_dict。跨 torch 版本恢复有失败风险（本机 2.6.0+cpu、2.9.1+cu126 与云端 2.13.0+cu130 三代并存）。**由于本方案不上传本机 `runs/`、云端从零开跑，本条在首次试训中不会触发**；仅当日后想把本地检查点拿到云端续训时才需要处理，届时优先在云端就地重训而非跨版本恢复。

### B5 —— 静默落 CPU 的检查（已通过）

`cli.py:50-53`、`coordinator.py:50-51` 在 CUDA 不可用时回退 CPU。云端若把 cuda 当普通请求名解析，可能悄悄用 CPU 跑很久。云端启动后必须第一时间确认实际设备，而不是只看配置里写了 `"device": "cuda"`。

云端实测 `doctor` 报 `cuda_available: true`、`device_selected: "cuda"`、`cuda_device_name: "NVIDIA A10"`、`cuda_device_count: 1`，且 `blockers: []`、`warnings: []`，本条通过。

## 3. 实际上传清单

| 内容 | 是否上传 | 说明 |
| --- | --- | --- |
| `assignment1/` 源码 + 配置 + 报告 | 是 | 314 文件 / 7.8 MB |
| `assignment1/vendor/`、`baselines/` | 是 | 冻结证据，不可覆盖 |
| `configs/training/*.json` | 是 | 路径为仓库根相对路径 |
| `experiments/results/`（除 training-speed） | 是 | 159 文件 / 6.9 MB，是证据 |
| `experiments/results/training-speed/` | 否 | 969 文件 / 455 MB，含 280 个 `.pt` |
| `runs/` | 否 | 2977 MB，本地证据；云端用新目录名 |
| `.venv-training/` | 否 | 1301 MB，且是 CPU 版 |

路径可移植性结论：配置中的 `runs_dir`、`b1_path` 都是仓库根相对路径；`checkpoints.py:171` 的代码哈希按 `training/` 目录内文件名计算。**硬约束是仓库层级**：仓库根必须正好是 `assignment1/` 的父目录，且命令在仓库根执行。

这条约束由代码里的相对层级写死，不是命名偏好：

| 位置 | 表达式 | 要求 |
| --- | --- | --- |
| `training/cli.py:28` | `parents[2]` | 仓库根 = `cli.py` 上两级 |
| `tests/training/test_lifecycle.py:162`、`test_preflight_fixes.py:145` | `parents[2] / "gomoku_ai.py"` | 同上 |
| `tests/training/test_shared_inference.py:273` | `parents[3]` | 测试模块根 |
| `experiments/benchmark_eval.py:16`、`tune_training_speed.py:24` | `parents[2]` | 同上 |

**实测教训**：首次上传时把 `assignment1/` 解压到了 `/mnt/workspace` 根目录，即仓库根变成了 `/mnt/workspace`。此时 `parents[2]` 恰好仍指向正确位置，所以 `doctor`/`smoke` 能通过——但**再多加一层目录就会全部算错**。已归位到 `/mnt/workspace/BME1322-AI-Assignments/`，使布局与本机一致。目录名本身无代码检查，改成这个名字只是为了与本机、与文档一致，避免日后混淆。

## 4. 实际执行顺序

已在云端执行完毕的（1–3），以及后续（4–5）：

1. **归位 + 自检**：仓库放到 `/mnt/workspace/BME1322-AI-Assignments`，跑 `python assignment1/verify_cloud_env.py --expect-gpu`。本机 3060 上也跑过同一脚本，得到 26 OK / 0 FAIL，作为对照基线。
2. **doctor**：校验配置、设备、`b1_path` 解析、磁盘与任务覆盖，不采样不更新。
3. **smoke**：`configs/training/smoke.json`（1 actor、5×5、`device: auto`）跑通采样—更新—检查点恢复。注意它**有意走 CPU**，不是 GPU 配置失效。
4. **benchmark**：`--max-seconds 180` 量 A10 的前向+反向吞吐、批推理延迟、PUCT 冷/热吞吐，用于定 actor 数与 `inference_batch`。
5. **全量 unittest**：实际 **200 项通过、5 项 Tk 跳过、27.7 s**（无桌面环境时 Tk 跳过属预期）；不接受 `ERROR`（尤其涉及 `gomoku_ai.py` 路径或 `parents` 的），因为它会暴露层级归位问题。

长训练前仍需注意：`PILOT_04_RESULTS.md` 记录发布 churn 已成为采样侧新瓶颈。

## 5. 未决问题

- **`a10-pilot-02` 的效果待实测**：`publish_interval: 1→10`、`max_version_lag: 4→25` 是否真能把 685 次发布压下来，见第 8 节。
- **GPU 侧并行度未动**：`search.batch_eval` 单树多叶并行是刻意未实现的功能，属独立算法改动，需单独授权与正确性验收。当前证据不支持优先做它（GPU 空闲 85.5%）。
- 是否复用本机 `runs/` 的历史检查点：本方案不复用（受 B4 限制），仅保留本地证据价值。
- 作业约束待用户确认：提交版本必须保留 Minimax + Alpha-Beta；学习模型的依赖、权重与评测环境许可按 `CLAUDE.md` 尚未确认，云端训练环境不应被当作已获许可的提交途径。
- 本机 C: 仅剩 4.4 GB；若后续需要大缓存，应改到 D:（剩 29.2 GB）。

## 6. 本次环境附带修复（本地）

工作区根目录 `BME1322-AI-Assignments` 原先缺少当前用户的完全控制权限项（`WRITE_OWNER`），导致受限模式下列目录与写入报 `Win32 5`。已用官方诊断脚本修复并复核通过，仓库外留有备份与回滚脚本：`..\dsh-acl-recovery\`。文件内容与所有者未变。

## 7. 云实例选型与实测环境

魔搭社区三种免费实例的取舍：

| 实例 | 判决 | 理由 |
| --- | --- | --- |
| GPU 环境（8 核 / 32 GB / 24 GB 显存，`cuda13.0.3-py312-torch2.13.0`） | **选用** | 24 GB 显存是本机 3060 的 4 倍，CUDA Graph 的 8 桶缓存余量充足；且是 Linux，正好补上从未验证过的 spawn 路径 |
| CPU 环境（8 核 / 32 GB，`py312-torch2.3.1`） | 未用 | 显存与 CUDA Graph 都用不上；镜像 torch 2.3.1 与本地 2.9.1 差距也大，不适合当数值基准 |
| AMD GPU（8 核 / 192 GB 显存，ROCm 7.2.3） | 排除 | 代码硬绑定 CUDA（`torch.cuda.CUDAGraph()`、`device="cuda"`、`torch.backends.cuda.matmul.allow_tf32`），共享推理整个按 CUDA Graph 写；192 GB 显存对 64 通道 4 残差块的网络无收益，适配成本远高于收益 |

实际拿到的实例与实测结果：

| 项 | 实测值 |
| --- | --- |
| Python | 3.12.13 |
| torch | 2.13.0+cu130，`cuda_available: true` |
| GPU | **NVIDIA A10，23819976704 B 显存（约 23.8 GB），`cuda_device_count: 1`** |
| CPU | 8 核 |
| 工作区 | `/mnt/workspace`（持久卷） |
| `doctor` | `status: ok`，`blockers: []`，`warnings: []` |
| `smoke` | `status: ok`，self/history/b1 各 1 局、**零故障**；`checkpoint_restore.reproduced: true`；`resume.accepted` 有值 |

冒烟覆盖的三个对手类别与检查点恢复均通过，说明 B1 教师策略在云端可正常加载。

**`disk_free_bytes` 不可信**：`doctor` 报 10.0 TiB 可用 / 10.2 TiB 总量，这是 NFS 上 `df` 显示的集群配额，不是本用户的限额。判断空间要按实际用量算，别按这个数字规划。

## 8. A10 基准数字与首轮试训（a10-pilot-01）

### 基准 benchmark（`--max-seconds 180`，`experiments/results/cloud-benchmark-01.json`）

| 项 | 实测 |
| --- | --- |
| 前向+反向 | 6,643 positions/s（batch 32） |
| 批推理 batch=1 | 0.00349 s/batch，286.7 states/s |
| 批推理 batch=8 | 0.00523 s/batch，1,531.7 states/s |
| 批推理 batch=32 | 0.00589 s/batch，5,437.4 states/s |
| PUCT 15×5 冷缓存 | 454.1 sims/s（72.19 ms / 32 模拟） |
| PUCT 15×5 热重复 | 2,835.8 sims/s（11.15 ms / 32 模拟） |
| PUCT 5×3 冷缓存 / 热重复 | 442.8 / 7,720.3 sims/s |

**actor 数结论：维持 16。** 每个冷 actor 约 450 sims/s 且几乎每步都要网络（15×5 冷跑 96 次模拟产生 99 个新状态），16 个合计约 7,200 states/s > GPU 上限 5,437 states/s。即 GPU 是瓶颈、CPU 侧有余量；砍到 8 个反而喂不饱 GPU。注意不能用"核数减一"估：actor 是纯 CPU 树搜索 + 共享推理，大部时间在等推理往返。

### 首轮试训结果（`a10-pilot-01`，3600 s 跑满正常收尾）

| 指标 | A10 云端（8 核） | 本机 PILOT-04（20 核） |
| --- | --- | --- |
| 更新数 | 280 | 1488 |
| `live_published` | 685 | 550 |
| `live_published` / 更新 | **2.45** | 0.37 |
| `version_lag_exceeded` | 426 | — |
| 推理请求 / 状态数 | 334 / 28,442,413 | — |
| `graph_captures` | **2,677** | — |
| `forward_s` 占墙钟 | **14.5%**（521.5 / 3600） | — |
| 检查点数 / 体积 | 713 / 2.8 GB | ~5253 文件 |
| 显存峰值 | 110 MB | — |

工程链路全部通过：`errors: 0`、`expired: 0`、共享推理与 CUDA Graph 在 Linux/A10 上正常工作。**B2 与 B3 至此闭环。**

### 瓶颈归因（两层，同一致因）

**① 发布 churn。** `coordinator.py:174-182` 的短路条件是 `if lag < self.publish_interval: return self.live`。`publish_interval: 1` 使该条件几乎永不成立，于是每次采样前都重写一份完整检查点。churn 比例在本机是 0.37，在这台 8 核机上恶化到 **2.45（6.6 倍）**——actor 抢不到 CPU 使滞后被拉开，进而更频繁触发快照。

**② CUDA Graph 被模型版本号冲垮。** 图缓存 key 是 `(handle.content_hash, bucket)`，缓存上限 16 个。每次发布新模型就是新 `content_hash`，**全部桶作废重捕**。685 次发布对应 2,677 次重捕（平均每请求 8 次）。

**结论：不要把工作挪到 GPU。** 单次模拟里网络仅约 0.45 ms，而冷缓存单次模拟耗时 2.2 ms，即**约 80% 是单线程 Python 树遍历**；且 GPU 本身空闲 85.5%（`forward_s` 仅占 14.5%）。问题是上层发布节奏，不是 GPU 算力不足。要动 GPU 侧就得重写 PUCT 树遍历与 virtual loss 同步，而 `search.batch_eval` 是 `TRAINING_GPU_REVIEW.md` 里刻意拒绝的，成本与风险都远高于先调发布节奏。

### 下一步（配置已备好，待执行）

`configs/training/a10-pilot-02.json`——相对 01 **只改三处**（已逐字段 diff 验证）：

| 字段 | 01 | 02 | 意图 |
| --- | --- | --- | --- |
| `publish_interval` | 1 | 10 | 短路条件变 `lag < 10`，滞后 1–9 时复用现有快照 |
| `max_version_lag` | 4 | 25 | 降低 `_enforce_version_lag` 触发快照的频率；必须 > `publish_interval` |
| `run.name` | a10-pilot-01 | a10-pilot-02 | 新目录，不覆盖 01 的证据 |

其余（actor 数、`inference_batch`、网络、搜索、评估）全部不动，保证 280 次更新是可对照的干净基线。

**预期**：`live_published` 与 `graph_captures` 应大幅下降，更新数上升。**若 `graph_captures` 仍居高不下**，说明桶大小分布（`1 << (count-1).bit_length()`，1–16 共 5 档 × 模型版本数）超出 16 个缓存位，届时再考虑调小 `inference_batch` 或提高图缓存上限。

## 9. 操作纪律与本次踩到的坑

### 取包必须带 `-C`，解压后必须立刻 `ls` 关键文件

本次连续两次在"解压到哪"上翻车，**两次都看起来成功了**：

| 轮次 | 错误 | 为什么没被发现 |
| --- | --- | --- |
| 第一次 | 解压到 `/mnt/workspace` 根，没建子目录 | `parents[2]` 恰好仍指向正确位置，`doctor`/`smoke` 照样通过 |
| 第二次 | `cd /mnt/workspace` 后解压，又建了一份 `assignment1/` | 包内容校验（280 条目、15 配置）全部正确，问题只在落点 |

根因是一直用相对路径解压而没指定目标。**正确做法**：

```bash
tar -xzf 包 -C /mnt/workspace/BME1322-AI-Assignments
ls -la /mnt/workspace/BME1322-AI-Assignments/assignment1/configs/training/   # 先确认
```

**先确认再删包**——第二次事故里先 `rm` 了 tar 包，把证据一起删掉，多花了一轮排查。

### Windows bsdtar 的 glob 形式 `--exclude` 会连带丢文件

实测 `bsdtar 3.8.8`：

```
tar -czf out.tar.gz --exclude='*.pyc' --exclude='__pycache__' assignment1
```

打出的包会把 `assignment1/configs/` 与 `assignment1/baselines/` **整个清空**（14 个训练配置 + 7 个基线文件全丢），而 tar 只报一个无关目录的 permission 警告，退出码 1，极易被当成"打包成功"。无通配符的路径排除（如 `--exclude='assignment1/runs'`）则正常。

因此上传包由 `assignment1/make_cloud_bundle.py` 生成：显式按路径部件与后缀过滤，并对关键文件清单做完整性校验，`RESULT : OK` 才算成功。产物约 1.29 MB，含全部配置与基线文件。

### 其他约束

- 免费实例只有 `/mnt/workspace` 是持久卷，容器内其他路径（含 `/tmp`）重启即丢。
- **训练日志不要写 `/tmp`。** 首轮把 stdout 重定向到 `/tmp/a10-pilot-01.log`，实例重启后丢失；应写到 `assignment1/runs/<run>/` 内。**判断进度与成败只认 `events.jsonl`**（在持久卷上，且每步追加）。
- **训练不产生 stdout。** `coordinator.py` 内没有任何 `print()`；`run.prints_every` 控制的是 `update` **事件**的粒度（`coordinator.py:362`），不是控制台输出。所以空日志不等于卡死，不要据此重启训练。
- **`df` 在 NFS 上显示集群配额**（`doctor` 报 10.0 TiB），不是本用户限额，不能用来规划空间。
- 单次实例有 8 小时上限，与 36 小时总配额是两回事；手动关机重启会更换主机名，但持久卷保留。
