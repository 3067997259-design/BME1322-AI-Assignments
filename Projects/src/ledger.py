"""Stateful EvidenceLedger for multi-step retrieval, crossref tracking, and multi-turn reuse."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .corpus import HandbookCorpus, SectionChunk


@dataclass
class EvidenceItem:
    section_id: str
    heading: str
    chapter_num: int
    line_range: str
    score: float
    bm25_score: float
    cosine_score: float
    source_tool: str
    round_added: int
    excerpt: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "section_id": self.section_id,
            "heading": self.heading,
            "chapter_num": self.chapter_num,
            "line_range": self.line_range,
            "score": round(self.score, 6),
            "bm25_score": round(self.bm25_score, 4),
            "cosine_score": round(self.cosine_score, 4),
            "source_tool": self.source_tool,
            "round_added": self.round_added,
        }


@dataclass
class ToolTrace:
    round_idx: int
    step: str
    tool_name: str
    args: dict[str, Any]
    summary: str
    elapsed_ms: float


@dataclass
class CalcRecord:
    expression: str
    ok: bool
    result: Any
    error: str | None = None


@dataclass
class EvidenceLedger:
    """Persistent structured memory across steps within a query and across follow-up turns."""

    session_id: str = "default"
    query_history: list[str] = field(default_factory=list)
    rewritten_queries: list[str] = field(default_factory=list)
    evidence: dict[str, EvidenceItem] = field(default_factory=dict)
    expanded_crossrefs: set[str] = field(default_factory=set)
    calc_records: list[CalcRecord] = field(default_factory=list)
    traces: list[ToolTrace] = field(default_factory=list)
    audit_notes: list[str] = field(default_factory=list)
    retries_used: int = 0

    def add_section(
        self,
        chunk: SectionChunk,
        score: float,
        bm25_score: float,
        cosine_score: float,
        source_tool: str,
        round_added: int,
        max_chars: int = 2000,
    ) -> bool:
        """Insert or upgrade an evidence chunk; returns True if newly added."""
        excerpt = chunk.text if len(chunk.text) <= max_chars else chunk.text[: max_chars - 1] + "…"
        existing = self.evidence.get(chunk.section_id)
        if existing is None:
            self.evidence[chunk.section_id] = EvidenceItem(
                section_id=chunk.section_id,
                heading=chunk.heading,
                chapter_num=chunk.chapter_num,
                line_range=chunk.line_range,
                score=score,
                bm25_score=bm25_score,
                cosine_score=cosine_score,
                source_tool=source_tool,
                round_added=round_added,
                excerpt=excerpt,
            )
            return True
        if score > existing.score:
            existing.score = score
            existing.bm25_score = max(existing.bm25_score, bm25_score)
            existing.cosine_score = max(existing.cosine_score, cosine_score)
        return False

    def add_trace(
        self,
        round_idx: int,
        step: str,
        tool_name: str,
        args: dict[str, Any],
        summary: str,
        elapsed_ms: float,
    ) -> None:
        self.traces.append(
            ToolTrace(
                round_idx=round_idx,
                step=step,
                tool_name=tool_name,
                args=args,
                summary=summary,
                elapsed_ms=round(elapsed_ms, 2),
            )
        )

    def add_calc(self, rec: dict[str, Any]) -> None:
        self.calc_records.append(
            CalcRecord(
                expression=str(rec.get("expression", "")),
                ok=bool(rec.get("ok", False)),
                result=rec.get("result"),
                error=rec.get("error"),
            )
        )

    def ranked_evidence(self, limit: int = 8) -> list[EvidenceItem]:
        items = sorted(
            self.evidence.values(),
            key=lambda x: (x.score, x.cosine_score, x.bm25_score),
            reverse=True,
        )
        return items[:limit]

    def max_retrieval_signals(self) -> tuple[float, float]:
        if not self.evidence:
            return 0.0, 0.0
        max_bm25 = max(e.bm25_score for e in self.evidence.values())
        max_cos = max(e.cosine_score for e in self.evidence.values())
        return max_bm25, max_cos

    def citation_whitelist(self) -> set[str]:
        return set(self.evidence.keys())

    def format_context_for_llm(self, max_sections: int = 7, per_section_chars: int = 1600) -> str:
        """Render the verified evidence pool into a compact citation-tagged context block."""
        selected = self.ranked_evidence(limit=max_sections)
        blocks: list[str] = []
        for idx, item in enumerate(selected, start=1):
            body = (
                item.excerpt
                if len(item.excerpt) <= per_section_chars
                else item.excerpt[: per_section_chars - 1] + "…"
            )
            blocks.append(
                f"=== 证据 {idx} [{item.section_id}] ({item.line_range}, 来源:{item.source_tool}) ===\n"
                f"标题: {item.heading}\n"
                f"{body}"
            )
        if self.calc_records:
            calc_lines = ["=== 本地安全计算器 calc_verify 结果 ==="]
            for c in self.calc_records:
                if c.ok:
                    calc_lines.append(f"- `{c.expression}` = `{c.result}`")
                else:
                    calc_lines.append(f"- `{c.expression}` -> 计算错误: {c.error}")
            blocks.append("\n".join(calc_lines))
        return "\n\n".join(blocks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "query_history": list(self.query_history),
            "rewritten_queries": list(self.rewritten_queries),
            "retries_used": self.retries_used,
            "evidence_count": len(self.evidence),
            "evidence": [e.to_dict() for e in self.ranked_evidence(limit=20)],
            "expanded_crossrefs": sorted(self.expanded_crossrefs),
            "calc_records": [
                {"expression": c.expression, "ok": c.ok, "result": c.result, "error": c.error}
                for c in self.calc_records
            ],
            "audit_notes": list(self.audit_notes),
            "traces": [
                {
                    "round": t.round_idx,
                    "step": t.step,
                    "tool": t.tool_name,
                    "args": t.args,
                    "summary": t.summary,
                    "elapsed_ms": t.elapsed_ms,
                }
                for t in self.traces
            ],
        }
