"""CourseBook-VerifyAgent: 5-step closed-loop evidence-verified QA agent.

Satisfies all 4 agent criteria:
1. Multi-step (5 dependent steps: Plan -> Retrieve/Expand/Calc -> Ledger Aggregate -> Draft -> Verify/Route)
2. Tool calls (hybrid_search, read_section, follow_crossref, calc_verify)
3. State persistence (EvidenceLedger retained across retry rounds and multi-turn follow-up queries)
4. Feedback correction (TwoStageVerifier triggers query rewrite retry up to 2 rounds, or grounded abstention)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from .baselines import RunResult
from .corpus import HandbookCorpus, canonicalize_section_id, extract_citations_from_text
from .ledger import EvidenceLedger
from .llm_client import LLMClientProtocol, parse_json_object
from .tools import HandbookToolkit, extract_query_hints
from .verifier import TwoStageVerifier, is_abstention_text

PLANNER_SYSTEM_PROMPT = """你是 BME1322 课程学习手册智能体的规划器（Planner）。
给定用户问题（以及可能的历史对话与上一轮缺口反馈），请拆解检索计划，输出合法 JSON：
{
  "intent": "single_fact" | "cross_chapter" | "numeric_calc" | "out_of_scope_suspect",
  "sub_queries": ["1至3条精炼的中英文混合检索词，每条聚焦一个概念或子问"],
  "target_sections": ["若问题明确提到具体小节号如 ch08 §8.1.1，则列出；否则为空数组"],
  "needs_crossref": true 或 false,
  "needs_calc": true 或 false,
  "calc_expressions": ["仅当问题本身给出具体数字可直接求值时填写纯数学表达式，如 0.95**10 * (-50)；否则留空数组"]
}
规则：
- 若问题对比多个概念或涉及跨章机制（如“结合第 A 章与第 B 章…”），必须为每个独立概念/章节各写一条独立子查询（每条只提对应那一章），并设 needs_crossref=true。
- 若问题要求代入数字计算、核验具体数值结果或复算算例（如后验概率、折现值、softmax、参数量、准确率等），必须设 needs_calc=true；能直接写出的算式填入 calc_expressions。
- 只输出 JSON，不要附加解释文本。"""


SYNTHESIZER_SYSTEM_PROMPT = """你是 BME1322 课程学习手册的严谨溯源作答器（Synthesizer）。
你必须**严格只依据**下方“EvidenceLedger 已采信手册证据”和“calc_verify 本地计算结果”回答问题。

硬性纪律：
1. 只能引用已采信证据中实际存在的章节编号，格式严格为 `[chXX §X.Y.Z]`（例如 `[ch18 §18.2]`）；严禁编造或凭记忆填写任何未出现在证据中的章节号。
2. 若问题涉及算例计算且已给出 `calc_verify` 结果，优先采用 `calc_verify` 的精确数值并写出对应手册公式步骤。
3. 若证据中**不包含**问题所问的新算法/外部模型/不存在的小节/偷换前提的目标实体，切勿强行作答或牵强附会，必须直接以 `[⊘] 手册依据不足：` 开头说明缺失内容。
4. 回答简洁、结构清晰、保留关键公式与数值。"""


CALC_EXTRACT_SYSTEM_PROMPT = """你是数值算式提取器。给定用户问题与已检索到的手册原文，请检查是否需要执行确定性数学计算来核验结果。
如果需要计算，给出 1–3 个可供 Python AST 安全计算器执行的纯数学表达式（支持 +, -, *, /, //, **, sqrt, exp, log, log2, floor, ceil, comb, softmax([...]), sigmoid(x), entropy([...]), bayes(prior, sens, fpr)）。
只输出 JSON：
{"expressions": ["表达式1", "..."]}
若无需数值计算，输出 {"expressions": []}。"""


@dataclass
class AgentConfig:
    max_retries: int = 2
    top_k_per_subquery: int = 4
    enable_crossref: bool = True
    enable_calc: bool = True
    enable_retry: bool = True
    enable_hard_citation_gate: bool = True
    system_name: str = "Ours_VerifyAgent"


class CourseBookVerifyAgent:
    """5-step closed-loop handbook QA agent with explicit ablation switches."""

    def __init__(
        self,
        corpus: HandbookCorpus,
        toolkit: HandbookToolkit,
        llm: LLMClientProtocol,
        config: AgentConfig | None = None,
    ) -> None:
        self.corpus = corpus
        self.toolkit = toolkit
        self.llm = llm
        self.config = config or AgentConfig()
        self.verifier = TwoStageVerifier(corpus, llm)

    def _plan(
        self,
        question: str,
        ledger: EvidenceLedger,
        round_idx: int,
        feedback_gap: str = "",
        suggested_rewrite: str = "",
    ) -> tuple[dict[str, Any], int, int]:
        t0 = time.perf_counter()
        prior_qs = ledger.query_history[-3:] if ledger.query_history else []
        known_secs = list(ledger.evidence.keys())[:10]

        user_msg = f"【当前问题】\n{question}\n"
        if prior_qs and len(prior_qs) > 1:
            user_msg += f"\n【同会话历史提问】\n{prior_qs[:-1]}\n"
        if known_secs:
            user_msg += f"\n【证据账本已有小节】\n{known_secs}\n"
        if feedback_gap:
            user_msg += (
                f"\n【上一轮核验失败反馈（第 {round_idx} 轮重检）】\n"
                f"缺口：{feedback_gap}\n"
                f"建议改写词：{suggested_rewrite}\n"
                f"请生成与之前不同的针对性补充检索词。"
            )

        res = self.llm.chat(
            messages=[
                {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
            max_tokens=300,
            json_mode=True,
        )
        parsed = parse_json_object(res.content) or {}

        sub_queries = [str(q).strip() for q in parsed.get("sub_queries", []) if str(q).strip()]
        if suggested_rewrite and suggested_rewrite not in sub_queries:
            sub_queries.insert(0, suggested_rewrite)
        if not sub_queries:
            sub_queries = [question]
        sub_queries = sub_queries[:3]

        target_sections: list[str] = []
        for raw_s in parsed.get("target_sections", []):
            norm = canonicalize_section_id(str(raw_s))
            if norm and norm not in target_sections:
                target_sections.append(norm)
        # Also extract explicit § hints deterministically from the question
        _, q_sec_hints = extract_query_hints(question)
        for s in q_sec_hints:
            if s not in target_sections:
                target_sections.append(s)

        plan = {
            "intent": str(parsed.get("intent", "single_fact")),
            "sub_queries": sub_queries,
            "target_sections": target_sections,
            "needs_crossref": bool(parsed.get("needs_crossref", False)) or len(sub_queries) > 1,
            "needs_calc": bool(parsed.get("needs_calc", False)),
            "calc_expressions": [
                str(e).strip() for e in parsed.get("calc_expressions", []) if str(e).strip()
            ][:3],
        }
        ledger.add_trace(
            round_idx=round_idx,
            step="Step1_Plan",
            tool_name="planner_llm",
            args={"round": round_idx, "feedback": bool(feedback_gap)},
            summary=f"intent={plan['intent']}, sub_queries={plan['sub_queries']}, crossref={plan['needs_crossref']}, calc={plan['needs_calc']}",
            elapsed_ms=(time.perf_counter() - t0) * 1000,
        )
        return plan, res.prompt_tokens, res.completion_tokens

    def _gather_evidence(
        self,
        question: str,
        plan: dict[str, Any],
        ledger: EvidenceLedger,
        round_idx: int,
    ) -> tuple[int, int]:
        pt_total, ct_total = 0, 0

        # Tool A: read_section for explicitly requested section IDs
        for sid in plan.get("target_sections", []):
            t0 = time.perf_counter()
            info = self.toolkit.read_section(sid)
            if info.get("exists"):
                sec = self.corpus.by_id[info["section_id"]]
                ledger.add_section(
                    sec,
                    score=0.06,
                    bm25_score=20.0,
                    cosine_score=0.5,
                    source_tool="read_section",
                    round_added=round_idx,
                )
                ledger.add_trace(
                    round_idx,
                    "Step2_Retrieve",
                    "read_section",
                    {"section_id": sid},
                    f"命中原文 {info['section_id']} ({info['line_range']})",
                    (time.perf_counter() - t0) * 1000,
                )
            else:
                ledger.audit_notes.append(f"显式请求的章节 {sid} 在手册中不存在")
                ledger.add_trace(
                    round_idx,
                    "Step2_Retrieve",
                    "read_section",
                    {"section_id": sid},
                    f"章节不存在: {sid}",
                    (time.perf_counter() - t0) * 1000,
                )

        # Tool B: hybrid_search for each sub-query
        new_hits_this_round: list[str] = []
        for sq in plan["sub_queries"]:
            ledger.rewritten_queries.append(sq)
            t0 = time.perf_counter()
            hits = self.toolkit.hybrid_search(sq, top_k=self.config.top_k_per_subquery)
            added_ids: list[str] = []
            for h in hits:
                sec = self.corpus.by_id[h.section_id]
                is_new = ledger.add_section(
                    sec,
                    score=h.rrf_score,
                    bm25_score=h.bm25_score,
                    cosine_score=h.cosine_score,
                    source_tool="hybrid_search",
                    round_added=round_idx,
                )
                if is_new:
                    added_ids.append(h.section_id)
                    new_hits_this_round.append(h.section_id)
            ledger.add_trace(
                round_idx,
                "Step2_Retrieve",
                "hybrid_search",
                {"query": sq, "top_k": self.config.top_k_per_subquery},
                f"返回 {[h.section_id for h in hits[:3]]}, 新增入账 {added_ids}",
                (time.perf_counter() - t0) * 1000,
            )

        # Tool C: follow_crossref (1-hop expansion along handbook explicit links)
        if self.config.enable_crossref and (plan.get("needs_crossref") or round_idx > 0):
            candidates = [
                e.section_id
                for e in ledger.ranked_evidence(limit=4)
                if e.section_id not in ledger.expanded_crossrefs
            ][:2]
            for sid in candidates:
                ledger.expanded_crossrefs.add(sid)
                t0 = time.perf_counter()
                linked = self.toolkit.follow_crossref(sid, query=question, max_targets=2)
                added_links: list[str] = []
                for lh in linked:
                    sec = self.corpus.by_id[lh.section_id]
                    # Give cross-referenced evidence a moderate RRF priority so it enters synthesis
                    if ledger.add_section(
                        sec,
                        score=max(lh.rrf_score, 0.019),
                        bm25_score=lh.bm25_score,
                        cosine_score=lh.cosine_score,
                        source_tool=f"follow_crossref({sid})",
                        round_added=round_idx,
                    ):
                        added_links.append(lh.section_id)
                ledger.add_trace(
                    round_idx,
                    "Step2_CrossRef",
                    "follow_crossref",
                    {"section_id": sid},
                    f"沿引用图谱展开 {[h.section_id for h in linked]}, 新增 {added_links}",
                    (time.perf_counter() - t0) * 1000,
                )

        # Tool D: calc_verify for numeric / formula problems
        if self.config.enable_calc and (plan.get("needs_calc") or plan.get("intent") == "numeric_calc"):
            exprs = list(plan.get("calc_expressions", []))
            if not exprs and ledger.evidence:
                # Ask lightweight extractor to produce AST expressions grounded in retrieved formulas
                ctx = ledger.format_context_for_llm(max_sections=4, per_section_chars=3000)
                t0 = time.perf_counter()
                cres = self.llm.chat(
                    messages=[
                        {"role": "system", "content": CALC_EXTRACT_SYSTEM_PROMPT},
                        {"role": "user", "content": f"【问题】\n{question}\n\n【相关手册原文】\n{ctx}"},
                    ],
                    temperature=0.0,
                    max_tokens=200,
                    json_mode=True,
                )
                pt_total += cres.prompt_tokens
                ct_total += cres.completion_tokens
                parsed_c = parse_json_object(cres.content) or {}
                exprs = [str(e).strip() for e in parsed_c.get("expressions", []) if str(e).strip()][:3]
                ledger.add_trace(
                    round_idx,
                    "Step2_CalcPlan",
                    "calc_extract_llm",
                    {},
                    f"抽取算式 {exprs}",
                    (time.perf_counter() - t0) * 1000,
                )

            existing_exprs = {c.expression for c in ledger.calc_records}
            for expr in exprs:
                if expr in existing_exprs:
                    continue
                t0 = time.perf_counter()
                out = self.toolkit.calc_verify(expr)
                ledger.add_calc(out)
                ledger.add_trace(
                    round_idx,
                    "Step2_Calc",
                    "calc_verify",
                    {"expression": expr},
                    f"ok={out['ok']}, result={out['result']}" if out["ok"] else f"err={out['error']}",
                    (time.perf_counter() - t0) * 1000,
                )

        return pt_total, ct_total

    def _synthesize(
        self,
        question: str,
        ledger: EvidenceLedger,
        round_idx: int,
        audit_feedback: str = "",
    ) -> tuple[str, int, int]:
        t0 = time.perf_counter()
        ctx = ledger.format_context_for_llm(max_sections=7, per_section_chars=3000)
        allowed_ids = ", ".join(f"[{e.section_id}]" for e in ledger.ranked_evidence(limit=7))
        extra_notes = "\n".join(f"- {n}" for n in ledger.audit_notes[-4:])

        user_prompt = (
            f"【允许引用的合法小节白名单】\n{allowed_ids}\n\n"
            f"【EvidenceLedger 已采信手册证据】\n{ctx}\n\n"
            f"【用户问题】\n{question}\n"
        )
        if extra_notes:
            user_prompt += f"\n【系统核查备注】\n{extra_notes}\n"
        if audit_feedback:
            user_prompt += f"\n【上轮核验器修正要求】\n{audit_feedback}\n"

        res = self.llm.chat(
            messages=[
                {"role": "system", "content": SYNTHESIZER_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=800,
        )
        ledger.add_trace(
            round_idx,
            "Step3_Synthesize",
            "synthesizer_llm",
            {"evidence_used": min(len(ledger.evidence), 7)},
            f"生成草稿 ({len(res.content)} 字符)",
            (time.perf_counter() - t0) * 1000,
        )
        return res.content, res.prompt_tokens, res.completion_tokens

    def _format_abstention(self, reason: str, ledger: EvidenceLedger) -> str:
        top_secs = ledger.ranked_evidence(limit=3)
        checked = "、".join(f"[{e.section_id}]（{e.heading}）" for e in top_secs) if top_secs else "无匹配小节"
        return (
            f"[⊘] 手册依据不足：{reason}。\n"
            f"已检索并核验的最相关章节：{checked}，均未找到直接支持该问题核心前提或结论的原文依据，故不作无根据推断。"
        )

    def run(self, question: str, ledger: EvidenceLedger | None = None) -> RunResult:
        t0 = time.perf_counter()
        if ledger is None:
            ledger = EvidenceLedger()
        ledger.query_history.append(question)
        ledger.retries_used = 0

        pt_sum = 0
        ct_sum = 0
        calls_sum = 0
        max_rounds = (1 + self.config.max_retries) if self.config.enable_retry else 1

        feedback_gap = ""
        suggested_rewrite = ""
        final_answer = ""
        final_abstained = True
        final_verdict_dict: dict[str, Any] = {}

        for round_idx in range(max_rounds):
            # Step 1: Plan / Rewrite
            plan, pt, ct = self._plan(
                question=question,
                ledger=ledger,
                round_idx=round_idx,
                feedback_gap=feedback_gap,
                suggested_rewrite=suggested_rewrite,
            )
            pt_sum += pt
            ct_sum += ct
            calls_sum += 1

            # Step 2: Execute deterministic local tools & update EvidenceLedger
            c_pt, c_ct = self._gather_evidence(question, plan, ledger, round_idx)
            if c_pt or c_ct:
                pt_sum += c_pt
                ct_sum += c_ct
                calls_sum += 1

            # Step 3: Synthesize grounded draft from EvidenceLedger
            draft, s_pt, s_ct = self._synthesize(
                question=question,
                ledger=ledger,
                round_idx=round_idx,
                audit_feedback=feedback_gap,
            )
            pt_sum += s_pt
            ct_sum += s_ct
            calls_sum += 1

            # Step 4: Two-stage Verification & Routing
            can_retry = self.config.enable_retry and (round_idx < self.config.max_retries)
            t_ver = time.perf_counter()
            ver = self.verifier.verify(
                question=question,
                draft=draft,
                ledger=ledger,
                can_retry=can_retry,
                enable_hard_gate=self.config.enable_hard_citation_gate,
            )
            # Account for verifier LLM call and exact token usage
            if ver.llm_called:
                calls_sum += 1
                pt_sum += ver.prompt_tokens
                ct_sum += ver.completion_tokens
            ledger.add_trace(
                round_idx,
                "Step4_Verify",
                "two_stage_verifier",
                {"can_retry": can_retry},
                f"decision={ver.decision} | {ver.reason}",
                (time.perf_counter() - t_ver) * 1000,
            )
            final_verdict_dict = ver.to_dict()

            # Step 5: Route -> PASS / RETRY / ABSTAIN
            if ver.decision == "PASS":
                final_answer = draft if draft.startswith("[✓]") else f"[✓] {draft}"
                final_abstained = False
                break
            if ver.decision == "RETRY" and can_retry:
                ledger.retries_used += 1
                feedback_gap = ver.missing_gap or ver.reason
                suggested_rewrite = ver.rewrite_query or question
                ledger.audit_notes.append(f"第 {round_idx + 1} 轮核验未通过：{ver.reason}")
                continue
            # ABSTAIN
            final_answer = self._format_abstention(ver.reason, ledger)
            final_abstained = True
            break

        dt = time.perf_counter() - t0
        citations = [] if final_abstained else extract_citations_from_text(final_answer)
        retrieved_sections = [e.section_id for e in ledger.ranked_evidence(limit=10)]

        return RunResult(
            system_name=self.config.system_name,
            question=question,
            answer=final_answer,
            abstained=final_abstained,
            citations=citations,
            retrieved_sections=retrieved_sections,
            steps_count=len(ledger.traces),
            retries_used=ledger.retries_used,
            elapsed_sec=dt,
            prompt_tokens=pt_sum,
            completion_tokens=ct_sum,
            llm_calls=calls_sum,
            metadata={
                "verification": final_verdict_dict,
                "ledger": ledger.to_dict(),
            },
        )
