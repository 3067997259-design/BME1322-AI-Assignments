# -*- coding: utf-8 -*-
"""assignment1.training — 研究用共享策略/价值网络训练子系统。

本包按 TRAINING_IMPLEMENTATION_PLAN.md 实现，独立于基础版课程提交：
`gomoku_ai.py` / GUI / 官方裁判不依赖此包，基础版只导入标准库。

PyTorch 只在 network/evaluator/learner/checkpoints 中按需导入；纯规则、
编码、搜索与调度的模块不强制需要 torch，便于在没有研究依赖时仍可运行
配置校验、编码单测与 doctor 的“缺失提示”分支（见 cli.doctor）。
"""

__all__ = []
