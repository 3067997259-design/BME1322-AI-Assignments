"""Two-stage Verifier: deterministic citation/numeric hard gate + LLM grounding audit."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .corpus import HandbookCorpus, extract_citations_from_text
from .ledger import EvidenceLedger
from .llm_client import LLMClientProtocol, parse_json_object

ABSTAIN_MARKERS = (
    "手册依据不足",
    "依据不足",
    "未收录",
    "没有收录",
    "未提及",
    "没有提及",
    "无法从手册",
    "无法回答",
    "未找到足够依据",
    "超出手册范围",
    "缺乏直接依据",
    "不存在该小节",
    "手册中未包含",
    "手册中没有",
)


def is_abstention_text(answer: str) -> bool:
    """Detect whether a model response explicitly abstains due to insufficient handbook evidence."""
    if not answer or not answer.strip():
        return True
    head = answer.strip()[:260]
    if "[⊘]" in head or "规范拒答" in head:
        return True
    return any(marker in head for marker in ABSTAIN_MARKERS)


@dataclass
class VerificationReport:
    decision: str  # "PASS" | "RETRY" | "ABSTAIN"
    citations_found: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)  # not in corpus at all
    ungrounded_citations: list[str] = field(default_factory=list)  # in corpus, but not retrieved into ledger
    supported: bool = False
    reason: str = ""
    missing_gap: str = ""
    rewrite_query: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_called: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "citations_found": self.citations_found,
            "invalid_citations": self.invalid_citations,
            "ungrounded_citations": self.ungrounded_citations,
            "supported": self.supported,
            "reason": self.reason,
            "missing_gap": self.missing_gap,
            "rewrite_query": self.rewrite_query,
        }


AUDIT_SYSTEM_PROMPT = """你是 BME1322 课程手册问答系统的严格证据核验器（Verifier）。
任务：仅依据给定的“已检索手册证据”和“本地计算结果”，核验“草稿回答”是否被原文充分、直接支撑。

严格判定准则：
1. 若问题询问了手册证据中**确实未提及**的新算法/新模型/外部指标/不存在的小节编号，或题目偷偷篡改了前提而证据中没有对应内容，必须判定 supported=false，且 verdict 设为 "abstain"（如果可能换词在手册其它章找到，才设为 "retry" 并给出新的中文/英文检索词 rewrite_query）。
2. 若问题属于手册内知识，但当前证据只覆盖了一半（例如跨章对比题只查到其中一章），必须设 supported=false, verdict="retry"，并给出针对缺失部分的精准 rewrite_query（可含目标章节关键词）。
3. 只有当草稿的核心结论、关键公式/数值和每条 `[chXX §X.Y.Z]` 出处都与给定证据一致、没有编造手册外事实时，才设 supported=true, verdict="pass"。

只输出一个合法 JSON 对象，字段如下：
{
  "supported": true 或 false,
  "verdict": "pass" 或 "retry" 或 "abstain",
  "reason": "不超过60字的简明核验结论",
  "missing_gap": "若未通过，指出缺失的实体或章节；通过则为空字符串",
  "rewrite_query": "若 verdict 为 retry，给出面向手册检索的简短改写查询词；否则为空字符串"
}"""


class TwoStageVerifier:
    """Combines deterministic citation/existence checks with LLM evidence-coverage auditing."""

    def __init__(self, corpus: HandbookCorpus, llm: LLMClientProtocol) -> None:
        self.corpus = corpus
        self.llm = llm

    def hard_check_citations(
        self,
        draft: str,
        ledger: EvidenceLedger,
    ) -> tuple[list[str], list[str], list[str]]:
        """Deterministic Stage-1 audit: verify every cited [chXX §X.Y.Z] exists & is in ledger."""
        found = extract_citations_from_text(draft)
        whitelist = ledger.citation_whitelist()
        invalid = [cid for cid in found if cid not in self.corpus.by_id]
        ungrounded = [cid for cid in found if cid in self.corpus.by_id and cid not in whitelist]
        return found, invalid, ungrounded

    def verify(
        self,
        question: str,
        draft: str,
        ledger: EvidenceLedger,
        can_retry: bool,
        enable_hard_gate: bool = True,
    ) -> VerificationReport:
        found, invalid, ungrounded = self.hard_check_citations(draft, ledger)
        draft_abstains = is_abstention_text(draft)

        # Stage 1: deterministic hard citation gate
        if enable_hard_gate and not draft_abstains:
            if invalid or ungrounded:
                bad_list = invalid + ungrounded
                decision = "RETRY" if can_retry else "ABSTAIN"
                return VerificationReport(
                    decision=decision,
                    citations_found=found,
                    invalid_citations=invalid,
                    ungrounded_citations=ungrounded,
                    supported=False,
                    reason=f"硬核验拦截非法或越界引文: {', '.join(bad_list)}",
                    missing_gap=f"请仅使用已检索账本中的合法章节编号，重新核查: {', '.join(bad_list)}",
                    rewrite_query=question,
                )
            if not found:
                decision = "RETRY" if can_retry else "ABSTAIN"
                return VerificationReport(
                    decision=decision,
                    citations_found=found,
                    invalid_citations=invalid,
                    ungrounded_citations=ungrounded,
                    supported=False,
                    reason="草稿未标注任何 [chXX §X.Y.Z] 手册出处",
                    missing_gap="回答缺少明确章节溯源标记",
                    rewrite_query=question,
                )

        # Stage 2: LLM grounding & coverage audit against ledger context
        context_text = ledger.format_context_for_llm(max_sections=7, per_section_chars=3000)
        user_prompt = (
            f"【用户问题】\n{question}\n\n"
            f"【已检索手册证据与算例核验】\n{context_text}\n\n"
            f"【草稿回答】\n{draft}\n\n"
            f"【补充状态】已重试次数={ledger.retries_used}，允许继续重检={can_retry}。"
        )
        res = self.llm.chat(
            messages=[
                {"role": "system", "content": AUDIT_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=320,
            json_mode=True,
        )
        parsed = parse_json_object(res.content) or {}
        supported = bool(parsed.get("supported", False))
        verdict = str(parsed.get("verdict", "")).strip().lower()
        reason = str(parsed.get("reason", "审计解析回退")).strip()
        missing_gap = str(parsed.get("missing_gap", "")).strip()
        rewrite_query = str(parsed.get("rewrite_query", "")).strip()

        # Reconcile verdict with draft abstention and retry budget
        if draft_abstains:
            if verdict == "retry" and can_retry and rewrite_query:
                return VerificationReport(
                    decision="RETRY",
                    citations_found=found,
                    invalid_citations=invalid,
                    ungrounded_citations=ungrounded,
                    supported=False,
                    reason=reason or "草稿倾向拒答，先尝试改写重检",
                    missing_gap=missing_gap,
                    rewrite_query=rewrite_query,
                    prompt_tokens=res.prompt_tokens,
                    completion_tokens=res.completion_tokens,
                    llm_called=True,
                )
            return VerificationReport(
                decision="ABSTAIN",
                citations_found=found,
                invalid_citations=invalid,
                ungrounded_citations=ungrounded,
                supported=False,
                reason=reason or "核验确认当前手册依据不足，执行规范拒答",
                missing_gap=missing_gap,
                rewrite_query="",
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
                llm_called=True,
            )

        if supported and verdict == "pass":
            return VerificationReport(
                decision="PASS",
                citations_found=found,
                invalid_citations=invalid,
                ungrounded_citations=ungrounded,
                supported=True,
                reason=reason or "证据覆盖充分且引文全部合法",
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
                llm_called=True,
            )

        if verdict == "retry" and can_retry:
            return VerificationReport(
                decision="RETRY",
                citations_found=found,
                invalid_citations=invalid,
                ungrounded_citations=ungrounded,
                supported=False,
                reason=reason or "证据覆盖不完整，触发改写重检",
                missing_gap=missing_gap,
                rewrite_query=rewrite_query or question,
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
                llm_called=True,
            )

        # Cannot retry further or verdict is abstain -> abstain safely
        return VerificationReport(
            decision="ABSTAIN",
            citations_found=found,
            invalid_citations=invalid,
            ungrounded_citations=ungrounded,
            supported=False,
            reason=reason or "经核验手册依据不足，拒绝无依据作答",
            missing_gap=missing_gap,
            rewrite_query="",
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            llm_called=True,
        )
