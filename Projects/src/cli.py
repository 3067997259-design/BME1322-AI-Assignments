"""Interactive CLI and reproducible live demo runner for CourseBook-VerifyAgent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import AgentConfig, CourseBookVerifyAgent
from .baselines import BM25Baseline, DirectLLMBaseline, NaiveRAGBaseline, RunResult
from .config import LLMConfig, resolve_handbook_dir
from .corpus import HandbookCorpus
from .ledger import EvidenceLedger
from .llm_client import OpenAICompatClient
from .tools import HandbookToolkit

DEMO_QUESTIONS = [
    (
        "场景 1 · 跨章关联检索（展示 Planner 拆解 + follow_crossref 跨章展开）",
        "根据手册，第 18 章 Transformer 相比第 16 章提到的 RNN 梯度消失以及第 17 章 CNN 的局部感受野分别解决了什么局限？请标明出处。",
    ),
    (
        "场景 2 · 医疗/课程数值算例核验（展示 calc_verify 安全计算器）",
        "在手册第 18 章 2 个词且 d_k=2 的自注意力数值示例中，给定 Q=K=[[1,0],[0,1]], V=[10,20]，请核验缩放点积、softmax 权重和最终加权输出，并标注小节出处。",
    ),
    (
        "场景 3 · 超纲对抗拒答（展示 Verifier 两级核验 + 规范拒答 [⊘] 防幻觉）",
        "根据 BME1322 课程手册第 19 章，请给出 DeepSeek-R1 论文中 GRPO（组相对策略优化）的目标函数公式及对应小节编号。",
    ),
]


def _print_result(res: RunResult, show_trace: bool = True) -> None:
    status_tag = "[⊘ 规范拒答]" if res.abstained else "[✓ 溯源通过]"
    print("=" * 78)
    print(f"系统: {res.system_name}  |  状态: {status_tag}  |  步骤: {res.steps_count}  |  重检: {res.retries_used} 轮  |  耗时: {res.elapsed_sec:.2f}s")
    print(f"引用出处: {res.citations if res.citations else '无（拒答或未标注）'}")
    print(f"检索入账 Top-5: {res.retrieved_sections[:5]}")
    if show_trace and "ledger" in res.metadata:
        print("-" * 78)
        print("执行轨迹（Step / Tool / Summary）：")
        for t in res.metadata["ledger"].get("traces", []):
            print(f"  [R{t['round']}] {t['step']:<17} | {t['tool']:<18} | {t['summary']} ({t['elapsed_ms']:.1f}ms)")
    print("-" * 78)
    print(res.answer)
    print("=" * 78)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BME1322 CourseBook-VerifyAgent CLI")
    parser.add_argument("--handbook-dir", type=str, default=None, help="Path to BME1322-2026F-ShanghaiTech repo")
    parser.add_argument(
        "--system",
        choices=["agent", "naive_rag", "direct_llm", "bm25"],
        default="agent",
        help="Which system to run",
    )
    parser.add_argument("--query", type=str, default=None, help="Single question to answer")
    parser.add_argument("--demo", action="store_true", help="Run the 3 built-in live demonstration scenarios")
    parser.add_argument("--interactive", action="store_true", help="Multi-turn interactive session (persists EvidenceLedger)")
    parser.add_argument("--model", type=str, default=None, help="Override OPENAI_MODEL")
    parser.add_argument("--base-url", type=str, default=None, help="Override OPENAI_BASE_URL")
    parser.add_argument("--json-out", type=str, default=None, help="Optional path to dump full RunResult JSON")
    args = parser.parse_args(argv)

    hb_dir = resolve_handbook_dir(args.handbook_dir)
    corpus = HandbookCorpus(hb_dir)
    toolkit = HandbookToolkit(corpus)
    stats = corpus.stats()
    print(
        f"[Index Ready] {stats['chapters']} 章 | {stats['sections']} 小节 | "
        f"{stats['total_chars']:,} 字符 | 显式跨节边 {stats['section_edges']} + 跨章边 {stats['chapter_edges']}"
    )

    if args.system == "bm25":
        runner = BM25Baseline(toolkit)
    else:
        llm = OpenAICompatClient(LLMConfig.from_env(model_override=args.model, base_url_override=args.base_url))
        if args.system == "direct_llm":
            runner = DirectLLMBaseline(llm)
        elif args.system == "naive_rag":
            runner = NaiveRAGBaseline(corpus, toolkit, llm)
        else:
            runner = CourseBookVerifyAgent(corpus, toolkit, llm, AgentConfig())

    results: list[dict] = []

    if args.demo:
        for title, q in DEMO_QUESTIONS:
            print(f"\n>>> {title}")
            print(f"Q: {q}")
            res = runner.run(q)
            _print_result(res)
            results.append(res.to_dict())
    elif args.query:
        res = runner.run(args.query)
        _print_result(res)
        results.append(res.to_dict())
    elif args.interactive:
        print("进入多轮追问模式（共享 EvidenceLedger 证据账本；输入 exit 退出，输入 reset 清空账本）：")
        shared_ledger = EvidenceLedger(session_id="interactive")
        while True:
            try:
                q = input("\n你 > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n已退出。")
                break
            if not q:
                continue
            if q.lower() in {"exit", "quit"}:
                break
            if q.lower() == "reset":
                shared_ledger = EvidenceLedger(session_id="interactive")
                print("[状态已重置] EvidenceLedger 已清空。")
                continue
            if isinstance(runner, CourseBookVerifyAgent):
                res = runner.run(q, ledger=shared_ledger)
            else:
                res = runner.run(q)
            _print_result(res)
            results.append(res.to_dict())
    else:
        parser.print_help()
        return 0

    if args.json_out and results:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已保存运行日志至: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
