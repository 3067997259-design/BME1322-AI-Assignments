"""Zero-cost offline unit test suite verifying corpus, tools, ledger, verifier, and agent loop."""

from __future__ import annotations

import json
import math
import unittest

from .agent import AgentConfig, CourseBookVerifyAgent
from .baselines import BM25Baseline
from .config import resolve_handbook_dir
from .corpus import HandbookCorpus, canonicalize_section_id, extract_citations_from_text
from .ledger import EvidenceLedger
from .llm_client import OfflineMockLLMClient
from .tools import HandbookToolkit, calc_verify


class TestCourseBookVerifyAgentOffline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hb_dir = resolve_handbook_dir()
        cls.corpus = HandbookCorpus(cls.hb_dir)
        cls.toolkit = HandbookToolkit(cls.corpus)

    def test_01_corpus_loading_and_graph(self) -> None:
        st = self.corpus.stats()
        self.assertEqual(st["chapters"], 20)
        self.assertGreaterEqual(st["sections"], 240)
        self.assertGreaterEqual(st["section_edges"], 35)
        self.assertGreater(st["chapter_edges"], 50)
        self.assertIn("ch08 §8.1.1", self.corpus.by_id)
        self.assertIn("ch18 §18.2", self.corpus.by_id)

    def test_02_citation_canonicalization_and_extraction(self) -> None:
        self.assertEqual(canonicalize_section_id("ch8 §8.1.1"), "ch08 §8.1.1")
        self.assertEqual(canonicalize_section_id("§18.2"), "ch18 §18.2")
        self.assertEqual(canonicalize_section_id("[ch04 §4.6.1]"), "ch04 §4.6.1")
        self.assertIsNone(canonicalize_section_id("0.669762"))
        found = extract_citations_from_text(
            "softmax 权重为 [0.669762, 0.330238]，矩阵 [10, 20]，详见 [ch18 §18.2] 与 [ch16 §16.1, ch17 §17.1]。"
        )
        self.assertEqual(found, ["ch18 §18.2", "ch16 §16.1", "ch17 §17.1"])

    def test_03_hybrid_retrieval_and_crossref(self) -> None:
        hits = self.toolkit.hybrid_search("自注意力机制 缩放因子 sqrt(d_k) softmax", top_k=5)
        top_ids = [h.section_id for h in hits]
        self.assertIn("ch18 §18.2", top_ids[:3])

        # ch18 §18.1 explicitly references ch16 and §18.4
        linked = self.toolkit.follow_crossref("ch18 §18.1", query="梯度消失 因果掩码", max_targets=3)
        linked_ids = [h.section_id for h in linked]
        self.assertTrue(any(s.startswith("ch18 §18.4") or s.startswith("ch16") for s in linked_ids))

    def test_04_safe_calc_verify_and_injection_block(self) -> None:
        r1 = calc_verify("0.95**10 * (-50)")
        self.assertTrue(r1["ok"])
        self.assertAlmostEqual(r1["result"], -29.936847, places=4)

        r2 = calc_verify("softmax([1/sqrt(2), 0])")
        self.assertTrue(r2["ok"])
        self.assertAlmostEqual(r2["result"][0], 0.669762, places=3)

        # Security check: arbitrary code execution MUST be rejected
        bad = calc_verify("__import__('os').system('echo pwned')")
        self.assertFalse(bad["ok"])
        bad2 = calc_verify("(1).__class__.__base__")
        self.assertFalse(bad2["ok"])

    def test_05_bm25_baseline_runs_deterministically(self) -> None:
        b0 = BM25Baseline(self.toolkit)
        r_ans = b0.run("马尔可夫决策过程五元组与马尔可夫性质")
        self.assertFalse(r_ans.abstained)
        self.assertTrue(any(s.startswith("ch08") for s in r_ans.retrieved_sections[:3]))

        r_abs = b0.run("量子引力弦理论中的卡拉比丘流形紧致化")
        self.assertTrue(r_abs.abstained)

    def test_06_agent_hard_gate_intercepts_fabricated_citation_and_retries(self) -> None:
        # Round 0: plan -> draft cites fake [ch99 §99.9] -> Hard gate intercepts & triggers RETRY
        # Round 1: plan -> draft cites real [ch18 §18.2] -> Verifier passes -> PASS
        mock_llm = OfflineMockLLMClient(
            responses=[
                # Round 0 Planner
                json.dumps({
                    "intent": "single_fact",
                    "sub_queries": ["自注意力机制 缩放因子 sqrt(d_k)"],
                    "target_sections": ["ch18 §18.2"],
                    "needs_crossref": False,
                    "needs_calc": False,
                    "calc_expressions": [],
                }),
                # Round 0 Synthesizer (intentionally fabricates non-existent [ch99 §99.9])
                "自注意力除以 sqrt(d_k) 可以稳定梯度 [ch99 §99.9]。",
                # (Stage-1 hard gate short-circuits here -> triggers Round 1 RETRY!)
                # Round 1 Planner
                json.dumps({
                    "intent": "single_fact",
                    "sub_queries": ["自注意力 缩放因子 softmax 梯度"],
                    "target_sections": ["ch18 §18.2"],
                    "needs_crossref": False,
                    "needs_calc": False,
                    "calc_expressions": [],
                }),
                # Round 1 Synthesizer (corrected to real ledger citation)
                "自注意力机制除以 \\sqrt{d_k} 以防点积过大导致 softmax 饱和与梯度消失 [ch18 §18.2]。",
                # Round 1 Verifier
                json.dumps({
                    "supported": True,
                    "verdict": "pass",
                    "reason": "引文与原文完全一致",
                    "missing_gap": "",
                    "rewrite_query": "",
                }),
            ]
        )
        agent = CourseBookVerifyAgent(self.corpus, self.toolkit, mock_llm, AgentConfig(max_retries=2))
        res = agent.run("为什么自注意力要除以 sqrt(d_k)？")
        self.assertFalse(res.abstained)
        self.assertEqual(res.retries_used, 1)
        self.assertEqual(res.citations, ["ch18 §18.2"])

    def test_07_agent_abstains_on_unsupported_query_and_persists_ledger(self) -> None:
        mock_llm = OfflineMockLLMClient(
            responses=[
                # Round 0 Planner
                json.dumps({
                    "intent": "out_of_scope_suspect",
                    "sub_queries": ["DeepSeek-R1 GRPO 组相对策略优化"],
                    "target_sections": [],
                    "needs_crossref": False,
                    "needs_calc": False,
                    "calc_expressions": [],
                }),
                # Round 0 Synthesizer
                "[⊘] 手册依据不足：检索到的第 19 章与第 10 章均未收录 DeepSeek-R1 或 GRPO 公式。",
                # Round 0 Verifier -> abstain immediately
                json.dumps({
                    "supported": False,
                    "verdict": "abstain",
                    "reason": "手册未收录 DeepSeek-R1 与 GRPO",
                    "missing_gap": "GRPO",
                    "rewrite_query": "",
                }),
            ]
        )
        ledger = EvidenceLedger(session_id="test_persist")
        agent = CourseBookVerifyAgent(self.corpus, self.toolkit, mock_llm, AgentConfig(max_retries=1))
        res = agent.run("请给出手册第 19 章中 DeepSeek-R1 的 GRPO 公式。")
        self.assertTrue(res.abstained)
        self.assertEqual(res.citations, [])
        # Also verify multi-turn ledger keeps history when explicitly passed
        _ = agent.run("测试持久账本", ledger=ledger)
        self.assertEqual(len(ledger.query_history), 1)
        self.assertGreater(len(ledger.evidence), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
