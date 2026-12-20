"""Fair baseline implementations (B0: BM25-only, B1: Direct LLM, B2: Single-turn Naive RAG)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from .corpus import HandbookCorpus, extract_citations_from_text
from .llm_client import LLMClientProtocol
from .tools import HandbookToolkit
from .verifier import is_abstention_text


@dataclass
class RunResult:
    """Unified output contract across B0, B1, B2, Ours, and all ablations."""

    system_name: str
    question: str
    answer: str
    abstained: bool
    citations: list[str] = field(default_factory=list)
    retrieved_sections: list[str] = field(default_factory=list)
    steps_count: int = 1
    retries_used: int = 0
    elapsed_sec: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_calls: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "system_name": self.system_name,
            "question": self.question,
            "answer": self.answer,
            "abstained": self.abstained,
            "citations": self.citations,
            "retrieved_sections": self.retrieved_sections,
            "steps_count": self.steps_count,
            "retries_used": self.retries_used,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "llm_calls": self.llm_calls,
            "metadata": self.metadata,
        }


DIRECT_LLM_SYSTEM = """你是 BME1322《人工智能》课程助教。请根据 BME1322 课程学习手册的知识准确回答问题。
要求：
1. 若回答，请尽量标注手册出处，格式为 `[chXX §X.Y.Z]`（例如 `[ch08 §8.1.1]`）。
2. 如果你认为该问题超出 BME1322 课程手册范围、所问概念手册未收录或前提有误，请以“手册依据不足：”开头明确拒答，不要编造公式或章节号。
3. 回答简明准确，保留关键术语、公式与数值结果。"""


NAIVE_RAG_SYSTEM = """你是 BME1322《人工智能》课程学习手册问答助手。请仅根据下方检索到的手册片段回答问题。
要求：
1. 每条核心结论必须标注对应片段的出处，格式严格为 `[chXX §X.Y.Z]`。
2. 仅依据给定片段作答；如果给定片段不足以回答问题或未收录所问内容，请以“手册依据不足：”开头明确拒答，不要编造。
3. 回答简明准确，保留关键术语、公式与数值结果。"""


class BM25Baseline:
    """B0: Pure BM25 retrieval baseline (zero LLM calls, score-threshold abstention)."""

    def __init__(self, toolkit: HandbookToolkit, abstain_threshold: float = 45.0, top_k: int = 5) -> None:
        self.toolkit = toolkit
        self.abstain_threshold = abstain_threshold
        self.top_k = top_k

    def run(self, question: str) -> RunResult:
        t0 = time.perf_counter()
        hits = self.toolkit.bm25_search(question, top_k=self.top_k)
        dt = time.perf_counter() - t0
        retrieved = [h.section_id for h in hits]
        top_score = hits[0].bm25_score if hits else 0.0

        if not hits or top_score < self.abstain_threshold:
            ans = (
                f"[⊘] 手册依据不足：纯 BM25 最高相关分仅 {top_score:.2f}（低于阈值 {self.abstain_threshold:.1f}）。"
                f"最接近小节：{', '.join(f'[{s}]' for s in retrieved[:3])}"
            )
            return RunResult(
                system_name="B0_BM25",
                question=question,
                answer=ans,
                abstained=True,
                citations=[],
                retrieved_sections=retrieved,
                steps_count=1,
                elapsed_sec=dt,
                metadata={"top_bm25": round(top_score, 4)},
            )

        lines = ["基于 BM25 关键词检索返回的 Top-3 手册原文片段："]
        cites: list[str] = []
        for h in hits[:3]:
            cites.append(h.section_id)
            lines.append(f"- [{h.section_id}] {h.heading}：{h.snippet}")
        return RunResult(
            system_name="B0_BM25",
            question=question,
            answer="\n".join(lines),
            abstained=False,
            citations=cites,
            retrieved_sections=retrieved,
            steps_count=1,
            elapsed_sec=dt,
            metadata={"top_bm25": round(top_score, 4)},
        )


class DirectLLMBaseline:
    """B1: Single-shot zero-retrieval LLM call (parametric memory baseline)."""

    def __init__(self, llm: LLMClientProtocol) -> None:
        self.llm = llm

    def run(self, question: str) -> RunResult:
        t0 = time.perf_counter()
        res = self.llm.chat(
            messages=[
                {"role": "system", "content": DIRECT_LLM_SYSTEM},
                {"role": "user", "content": question},
            ],
            temperature=0.0,
            max_tokens=700,
        )
        dt = time.perf_counter() - t0
        ans = res.content
        abstained = is_abstention_text(ans)
        cites = [] if abstained else extract_citations_from_text(ans)
        return RunResult(
            system_name="B1_DirectLLM",
            question=question,
            answer=ans,
            abstained=abstained,
            citations=cites,
            retrieved_sections=[],
            steps_count=1,
            elapsed_sec=dt,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            llm_calls=1,
        )


class NaiveRAGBaseline:
    """B2: Single-turn Naive RAG (one hybrid retrieval Top-4 + one LLM generation, no verification loop)."""

    def __init__(self, corpus: HandbookCorpus, toolkit: HandbookToolkit, llm: LLMClientProtocol, top_k: int = 4) -> None:
        self.corpus = corpus
        self.toolkit = toolkit
        self.llm = llm
        self.top_k = top_k

    def run(self, question: str) -> RunResult:
        t0 = time.perf_counter()
        hits = self.toolkit.hybrid_search(question, top_k=self.top_k)
        retrieved = [h.section_id for h in hits]

        ctx_blocks: list[str] = []
        for idx, h in enumerate(hits, start=1):
            sec = self.corpus.by_id[h.section_id]
            body = sec.text[:3000] + ("…" if len(sec.text) > 3000 else "")
            ctx_blocks.append(f"=== 片段 {idx} [{sec.section_id}] {sec.heading} ===\n{body}")

        user_prompt = f"【检索到的手册片段】\n" + "\n\n".join(ctx_blocks) + f"\n\n【用户问题】\n{question}"
        res = self.llm.chat(
            messages=[
                {"role": "system", "content": NAIVE_RAG_SYSTEM},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=750,
        )
        dt = time.perf_counter() - t0
        ans = res.content
        abstained = is_abstention_text(ans)
        cites = [] if abstained else extract_citations_from_text(ans)
        return RunResult(
            system_name="B2_NaiveRAG",
            question=question,
            answer=ans,
            abstained=abstained,
            citations=cites,
            retrieved_sections=retrieved,
            steps_count=2,
            elapsed_sec=dt,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            llm_calls=1,
            metadata={"top_cosine": round(hits[0].cosine_score, 4) if hits else 0.0},
        )
