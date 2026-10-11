# -*- coding: utf-8 -*-
"""PUCT 叶估值适配器（无 torch 依赖）。

PUCT 只要求可调用对象 ``(board, player, n, k) -> (priors, value)``；适配器把
Evaluator/RemoteEvaluator 包装成该签名。放在独立模块是为了让共享推理的 actor
进程导入它时不经过 evaluator（evaluator 顶层导入 torch）。
"""
from __future__ import annotations


class SearchAdapter:
    def __init__(self, evaluator, model_id, *, use_cache=True):
        self.evaluator = evaluator
        self.model_id = model_id
        self.use_cache = use_cache

    def __call__(self, board, player, n, k):
        return self.evaluator.evaluate_state(board, player, n, k, self.model_id,
                                             use_cache=self.use_cache)

    def evaluate_batch(self, items):
        """items: [(board, player, n, k), ...]；返回同序的 (priors, value) 列表。

        evaluator 若实现批量接口则一次往返；否则退化逐项调用（批量叶收集仍生效）。
        """
        batch = getattr(self.evaluator, "evaluate_batch", None)
        if batch is None:
            return [self.evaluator.evaluate_state(b, p, n, k, self.model_id,
                                                  use_cache=self.use_cache)
                    for b, p, n, k in items]
        return batch(items, self.model_id, use_cache=self.use_cache)
