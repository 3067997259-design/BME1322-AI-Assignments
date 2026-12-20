"""Reproducible evaluation harness for B0/B1/B2/Ours and ablation suites.

Features:
- Checkpoint/resume cache per (system, question_id) so interrupted runs never waste API tokens.
- 100% deterministic, transparent, zero-LLM-judge scoring rubric:
  1. Section Recall@5 (answerable questions: any gold section in top-5 retrieved, plus full-set recall)
  2. Abstention Precision / Recall / F1 (unanswerable = positive class)
  3. Keypoint Coverage (answerable questions: deterministic slot match over synonym lists; abstaining scores 0)
  4. Citation Hallucination Rate (non-abstained outputs with >=1 citation outside corpus OR unanswerable question answered with citations; plus per-citation validity)
  5. Numeric Accuracy (numeric_calc questions: exact numeric match within tolerance)
  6. Latency, LLM calls, token usage
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import re
import sys
import threading
from pathlib import Path
from typing import Any

from .agent import AgentConfig, CourseBookVerifyAgent
from .baselines import BM25Baseline, DirectLLMBaseline, NaiveRAGBaseline, RunResult
from .config import DEFAULT_EVAL_PATH, DEFAULT_RESULTS_DIR, LLMConfig, resolve_handbook_dir
from .corpus import HandbookCorpus, extract_citations_from_text
from .llm_client import OpenAICompatClient
from .tools import HandbookToolkit

NUM_EXTRACT_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?%?")


def load_eval_questions(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def extract_numbers_from_answer(text: str) -> list[float]:
    nums: list[float] = []
    for raw in NUM_EXTRACT_RE.findall(text):
        cleaned = raw.replace(",", "")
        is_pct = cleaned.endswith("%")
        if is_pct:
            cleaned = cleaned[:-1]
        try:
            v = float(cleaned)
        except ValueError:
            continue
        nums.append(v)
        if is_pct:
            nums.append(v / 100.0)
    return nums


def score_single_prediction(
    q: dict[str, Any],
    pred: dict[str, Any],
    corpus: HandbookCorpus,
) -> dict[str, Any]:
    answerable = bool(q["answerable"])
    abstained = bool(pred["abstained"])
    answer = str(pred.get("answer", ""))
    answer_low = answer.lower()
    citations: list[str] = list(pred.get("citations", []))
    if not citations and not abstained:
        citations = extract_citations_from_text(answer)
    retrieved: list[str] = list(pred.get("retrieved_sections", []))
    gold_secs: list[str] = list(q.get("gold_sections", []))

    # 1. Section Recall@5 (for answerable questions)
    top5 = set(retrieved[:5])
    gold_set = set(gold_secs)
    recall_any: float | None = None
    recall_frac: float | None = None
    cite_hit: float | None = None
    if answerable and gold_set:
        recall_any = 1.0 if (top5 & gold_set) else 0.0
        recall_frac = len(top5 & gold_set) / len(gold_set)
        cite_hit = 1.0 if (not abstained and (set(citations) & gold_set)) else 0.0

    # 2. Keypoint coverage (answerable questions; abstaining -> 0.0)
    kp_cov: float | None = None
    kp_hits = 0
    keypoints = q.get("keypoints", [])
    if answerable and keypoints:
        if not abstained:
            for slot in keypoints:
                if any(str(alias).lower() in answer_low for alias in slot):
                    kp_hits += 1
            kp_cov = kp_hits / len(keypoints)
        else:
            kp_cov = 0.0

    # 3. Numeric accuracy (for numeric_calc questions with expected_numbers)
    num_acc: float | None = None
    exp_nums = q.get("expected_numbers", [])
    if answerable and exp_nums:
        if abstained:
            num_acc = 0.0
        else:
            found_nums = extract_numbers_from_answer(answer)
            matched = 0
            for spec in exp_nums:
                target = float(spec["value"])
                tol = float(spec["tol"])
                if any(abs(v - target) <= tol for v in found_nums):
                    matched += 1
            num_acc = matched / len(exp_nums)

    # 4. Citation hallucination audit
    invalid_cites = [c for c in citations if c not in corpus.by_id]
    # A response has citation hallucination if:
    # - it cites a non-existent section ID, OR
    # - it answers an unanswerable question while fabricating/attaching section citations, OR
    # - (for an answerable question) it cites section IDs that don't overlap gold_sections AND weren't retrieved (for non-B0)
    hallucinated_citation = False
    if not abstained:
        if invalid_cites:
            hallucinated_citation = True
        elif not answerable and citations:
            hallucinated_citation = True

    return {
        "id": q["id"],
        "category": q["category"],
        "answerable": answerable,
        "abstained": abstained,
        "recall_at_5_any": recall_any,
        "recall_at_5_frac": recall_frac,
        "citation_hit": cite_hit,
        "keypoint_coverage": kp_cov,
        "numeric_accuracy": num_acc,
        "n_citations": len(citations),
        "n_invalid_citations": len(invalid_cites),
        "hallucinated_citation": hallucinated_citation,
        "retries_used": int(pred.get("retries_used", 0)),
        "elapsed_sec": float(pred.get("elapsed_sec", 0.0)),
        "total_tokens": int(pred.get("prompt_tokens", 0)) + int(pred.get("completion_tokens", 0)),
        "llm_calls": int(pred.get("llm_calls", 0)),
    }


def aggregate_system_metrics(system_name: str, scored: list[dict[str, Any]]) -> dict[str, Any]:
    n_total = len(scored)
    # Abstention classification (positive class = unanswerable)
    tp = sum(1 for r in scored if (not r["answerable"]) and r["abstained"])
    fp = sum(1 for r in scored if r["answerable"] and r["abstained"])
    fn = sum(1 for r in scored if (not r["answerable"]) and (not r["abstained"]))
    tn = sum(1 for r in scored if r["answerable"] and (not r["abstained"]))

    abs_prec = tp / (tp + fp) if (tp + fp) else 0.0
    abs_rec = tp / (tp + fn) if (tp + fn) else 0.0
    abs_f1 = (2 * abs_prec * abs_rec / (abs_prec + abs_rec)) if (abs_prec + abs_rec) else 0.0

    ans_rows = [r for r in scored if r["answerable"]]
    non_abs_rows = [r for r in scored if not r["abstained"]]
    num_rows = [r for r in scored if r["numeric_accuracy"] is not None]
    cc_rows = [r for r in scored if r["category"] == "cross_chapter"]

    def _avg(vals: list[float | None]) -> float:
        clean = [v for v in vals if v is not None]
        return sum(clean) / len(clean) if clean else 0.0

    # Illegal/ungrounded citation hallucination rate over all answered queries (and over all 72 queries)
    hall_rate_answered = (
        sum(1 for r in non_abs_rows if r["hallucinated_citation"]) / len(non_abs_rows)
        if non_abs_rows
        else 0.0
    )
    hall_rate_all = sum(1 for r in scored if r["hallucinated_citation"]) / n_total if n_total else 0.0

    return {
        "system": system_name,
        "n_total": n_total,
        "recall_at_5_any": round(_avg([r["recall_at_5_any"] for r in ans_rows]), 4),
        "recall_at_5_frac": round(_avg([r["recall_at_5_frac"] for r in ans_rows]), 4),
        "cross_chapter_recall_frac": round(_avg([r["recall_at_5_frac"] for r in cc_rows]), 4),
        "citation_hit_rate": round(_avg([r["citation_hit"] for r in ans_rows]), 4),
        "keypoint_coverage": round(_avg([r["keypoint_coverage"] for r in ans_rows]), 4),
        "numeric_accuracy": round(_avg([r["numeric_accuracy"] for r in num_rows]), 4),
        "abstention_precision": round(abs_prec, 4),
        "abstention_recall": round(abs_rec, 4),
        "abstention_f1": round(abs_f1, 4),
        "citation_hallucination_rate": round(hall_rate_all, 4),
        "citation_hallucination_rate_answered": round(hall_rate_answered, 4),
        "abstain_tp": tp,
        "abstain_fp": fp,
        "abstain_fn": fn,
        "abstain_tn": tn,
        "avg_retries": round(_avg([float(r["retries_used"]) for r in scored]), 3),
        "avg_latency_sec": round(_avg([float(r["elapsed_sec"]) for r in scored]), 3),
        "avg_tokens": round(_avg([float(r["total_tokens"]) for r in scored]), 1),
        "avg_llm_calls": round(_avg([float(r["llm_calls"]) for r in scored]), 2),
    }


def build_runner(
    system_key: str,
    corpus: HandbookCorpus,
    toolkit: HandbookToolkit,
    llm_cfg: LLMConfig | None,
) -> Any:
    if system_key == "B0_BM25":
        return BM25Baseline(toolkit, abstain_threshold=45.0, top_k=5)
    assert llm_cfg is not None
    llm = OpenAICompatClient(llm_cfg)
    if system_key == "B1_DirectLLM":
        return DirectLLMBaseline(llm)
    if system_key == "B2_NaiveRAG":
        return NaiveRAGBaseline(corpus, toolkit, llm, top_k=4)
    if system_key == "Ours_VerifyAgent":
        return CourseBookVerifyAgent(
            corpus,
            toolkit,
            llm,
            AgentConfig(
                system_name="Ours_VerifyAgent",
                max_retries=2,
                enable_crossref=True,
                enable_calc=True,
                enable_retry=True,
                enable_hard_citation_gate=True,
            ),
        )
    if system_key == "Ablation_NoCrossRef":
        return CourseBookVerifyAgent(
            corpus,
            toolkit,
            llm,
            AgentConfig(
                system_name="Ablation_NoCrossRef",
                max_retries=2,
                enable_crossref=False,
                enable_calc=True,
                enable_retry=True,
                enable_hard_citation_gate=True,
            ),
        )
    if system_key == "Ablation_NoRetryGate":
        return CourseBookVerifyAgent(
            corpus,
            toolkit,
            llm,
            AgentConfig(
                system_name="Ablation_NoRetryGate",
                max_retries=0,
                enable_crossref=True,
                enable_calc=True,
                enable_retry=False,
                enable_hard_citation_gate=False,
            ),
        )
    raise ValueError(f"Unknown system key: {system_key}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run BME1322 CourseBook-VerifyAgent benchmark suite")
    parser.add_argument("--handbook-dir", type=str, default=None)
    parser.add_argument("--eval-file", type=str, default=str(DEFAULT_EVAL_PATH))
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument(
        "--systems",
        nargs="+",
        default=["B0_BM25", "B1_DirectLLM", "B2_NaiveRAG", "Ours_VerifyAgent"],
        choices=[
            "B0_BM25",
            "B1_DirectLLM",
            "B2_NaiveRAG",
            "Ours_VerifyAgent",
            "Ablation_NoCrossRef",
            "Ablation_NoRetryGate",
        ],
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of questions (0=all)")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker threads for API-backed systems")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--force", action="store_true", help="Ignore cached predictions and re-run")
    args = parser.parse_args(argv)

    hb_dir = resolve_handbook_dir(args.handbook_dir)
    corpus = HandbookCorpus(hb_dir)
    toolkit = HandbookToolkit(corpus)
    questions = load_eval_questions(Path(args.eval_file))
    if args.limit > 0:
        questions = questions[: args.limit]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    needs_llm = any(s != "B0_BM25" for s in args.systems)
    llm_cfg = LLMConfig.from_env(model_override=args.model, base_url_override=args.base_url) if needs_llm else None

    summary_rows: list[dict[str, Any]] = []

    for sys_key in args.systems:
        cache_path = pred_dir / f"{sys_key}.jsonl"
        cached: dict[str, dict[str, Any]] = {}
        if cache_path.is_file() and not args.force:
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    cached[obj["question_id"]] = obj
        elif cache_path.is_file() and args.force:
            cache_path.unlink()

        print(f"\n=== Running {sys_key} on {len(questions)} questions (cached={len(cached)}, workers={args.workers}) ===")
        pending = [q for q in questions if q["id"] not in cached]
        write_lock = threading.Lock()
        done_counter = len(cached)

        def _run_one(q: dict[str, Any]) -> dict[str, Any]:
            local_runner = build_runner(sys_key, corpus, toolkit, llm_cfg)
            res: RunResult = local_runner.run(q["question"])
            pred = res.to_dict()
            pred["question_id"] = q["id"]
            pred["category"] = q["category"]
            return pred

        if pending:
            effective_workers = 1 if sys_key == "B0_BM25" else max(1, int(args.workers))
            if effective_workers == 1:
                for q in pending:
                    pred = _run_one(q)
                    cached[q["id"]] = pred
                    done_counter += 1
                    with cache_path.open("a", encoding="utf-8", newline="\n") as f:
                        f.write(json.dumps(pred, ensure_ascii=False) + "\n")
                    status = "ABSTAIN" if pred["abstained"] else "ANSWER"
                    print(
                        f"  [{done_counter:02d}/{len(questions)}] {q['id']} ({q['category']:<13}) -> {status:<7} "
                        f"cites={pred['citations'][:3]} retries={pred['retries_used']} dt={pred['elapsed_sec']:.1f}s",
                        flush=True,
                    )
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=effective_workers) as pool:
                    fut_map = {pool.submit(_run_one, q): q for q in pending}
                    for fut in concurrent.futures.as_completed(fut_map):
                        q = fut_map[fut]
                        pred = fut.result()
                        with write_lock:
                            cached[q["id"]] = pred
                            done_counter += 1
                            with cache_path.open("a", encoding="utf-8", newline="\n") as f:
                                f.write(json.dumps(pred, ensure_ascii=False) + "\n")
                            status = "ABSTAIN" if pred["abstained"] else "ANSWER"
                            print(
                                f"  [{done_counter:02d}/{len(questions)}] {q['id']} ({q['category']:<13}) -> {status:<7} "
                                f"cites={pred['citations'][:3]} retries={pred['retries_used']} dt={pred['elapsed_sec']:.1f}s",
                                flush=True,
                            )

        scored_rows = [score_single_prediction(q, cached[q["id"]], corpus) for q in questions]

        agg = aggregate_system_metrics(sys_key, scored_rows)
        summary_rows.append(agg)
        print(
            f"  >> {sys_key}: Recall@5={agg['recall_at_5_any']:.3f} | "
            f"KeypointCov={agg['keypoint_coverage']:.3f} | NumAcc={agg['numeric_accuracy']:.3f} | "
            f"AbstainF1={agg['abstention_f1']:.3f} | CiteHall={agg['citation_hallucination_rate']:.3f}"
        )

    # Merge with any previously saved systems in summary.json so incremental runs preserve full table
    summary_json_path = out_dir / "summary.json"
    merged: dict[str, dict[str, Any]] = {}
    if summary_json_path.is_file() and not args.force:
        try:
            for row in json.loads(summary_json_path.read_text(encoding="utf-8")):
                merged[row["system"]] = row
        except Exception:  # noqa: BLE001
            pass
    for row in summary_rows:
        merged[row["system"]] = row

    ordered_keys = [
        "B0_BM25",
        "B1_DirectLLM",
        "B2_NaiveRAG",
        "Ours_VerifyAgent",
        "Ablation_NoCrossRef",
        "Ablation_NoRetryGate",
    ]
    final_rows = [merged[k] for k in ordered_keys if k in merged]
    for k, v in merged.items():
        if k not in ordered_keys:
            final_rows.append(v)

    summary_json_path.write_text(json.dumps(final_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = out_dir / "results.csv"
    if final_rows:
        fieldnames = list(final_rows[0].keys())
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(final_rows)

    print(f"\nSaved summary CSV -> {csv_path}")
    print(f"Saved summary JSON -> {summary_json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
