# `assignment1/vendor/`：教师裁判原件

本目录存放**未作任何修改**的教师提供原件，与官方 ZIP 中的原始字节保持一致；不得为收集指标或便于调用而改动。

## 文件与来源

| 文件 | 来源 | 用途 |
| --- | --- | --- |
| `arena.py` | `../作业/assignment-1-code.zip`（工作区仓库上一级）→ 原题附件 | 官方统一裁判（Gomoku AI Protocol v1），用于交叉核对自测的胜率与规则 |

参考随机 AI 原件放在 `assignment1/random_ai.py`（同样来自该 ZIP，原样且可独立加载）。

## 校验信息（SHA-256）

2026-09-29 从 ZIP 原样解出，与 ZIP 内字节一致：

```
b719af6343b037da60f044ec1cf100133fbbc850175eac837d01ac7600130bf3  arena.py
86bb8a1fecb85e8a207bc904d4bb262caf38081340890bbd7dfb46e5f83d33f0  random_ai.py
```

原地复核命令（从仓库根目录）：

```powershell
python -c "import hashlib;print('arena  ', hashlib.sha256(open('assignment1/vendor/arena.py','rb').read()).hexdigest())"
python -c "import hashlib;print('random ', hashlib.sha256(open('assignment1/random_ai.py','rb').read()).hexdigest())"
```

**说明：** 计划 §2 已核对 PDF 全文。裁判程序确认以下实现约定（实现 `gomoku_ai.py` 时必须遵守，见对应测试）：

- 用 `importlib.util.spec_from_file_location` 直接由绝对路径加载；不会把 AI 所在目录加入 `sys.path`，故 `gomoku_ai.py` 只能 import 标准库且不能依赖 cwd。
- `GomokuAI(player_id, board_size, win_length)`；`get_move(board, last_opponent_move, time_limit) -> (row, col)`。`board` 为每步传入的副本（可自由读取，AI 不应假定可变引用；本实现仍按只读对待，只在私有副本上搜索）。
- **超时的强制方式**：裁判在 daemon 线程里调 `get_move`，主线程 `join(time_limit)` 后若仍存活即判负并**不再向该 AI 发出后续调用**（线程残留由进程退出回收）。所以 AI 自身的时间管理仍必须可靠，不能依赖裁判兜底。
- `--board` 最小 3，要求 `3 <= --win <= --board`，`--time > 0`，`--games >= 1`。`--games` 逐局交换先后手（偶数局 A 执黑）。
- **评分按显示名累计**（`score[name_a]`），且 `NAME` 缺省时会回退到父目录名/文件 stem。官方裁判对**同名列**的汇总不可靠，因此实验脚本须保留逐局结果，用「实例 + 棋色」而非显示名做汇总键。
