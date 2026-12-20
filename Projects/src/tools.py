"""Deterministic local tool suite for CourseBook-VerifyAgent.

Tools:
1. hybrid_search(): BM25 + word/char TF-IDF cosine via Reciprocal Rank Fusion (RRF)
2. read_section(): exact section retrieval & ID existence check
3. follow_crossref(): 1-hop traversal over handbook cross-section / cross-chapter links
4. calc_verify(): strict AST-whitelisted math evaluator for verifying textbook examples
"""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from .corpus import HandbookCorpus, SectionChunk, canonicalize_section_id

CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
ALNUM_TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_\-\.]*|\d+(?:\.\d+)?")
CHAPTER_HINT_RE = re.compile(r"(?:第\s*(\d{1,2})\s*章|ch\s*0?(\d{1,2})\b|§\s*(\d{1,2})\.)", re.IGNORECASE)
SECTION_HINT_RE = re.compile(r"(?:ch\s*0?(\d{1,2})\s*)?§\s*(\d{1,2}\.\d+(?:\.\d+)?)", re.IGNORECASE)

# Minimal stopword filter for noisy Chinese function words in BM25
ZH_STOPWORDS = {
    "的", "了", "在", "是", "和", "与", "或", "中", "对", "为", "将", "被",
    "有", "不", "也", "都", "而", "及", "以", "上", "下", "这", "那", "其",
    "请", "问", "什么", "如何", "怎么", "为什么", "哪些", "是否", "说明", "介绍",
    "手册", "课程", "根据", "结合", "分析", "给出", "计算", "比较",
}


def tokenize_mixed(text: str) -> list[str]:
    """Deterministic mixed Chinese + English + formula tokenizer without external deps."""
    if not text:
        return []
    tokens: list[str] = []
    # English / numeric / formula identifiers
    for tok in ALNUM_TOKEN_RE.findall(text.lower()):
        if len(tok) >= 1:
            tokens.append(tok)
            if "-" in tok:
                tokens.extend(p for p in tok.split("-") if p)
    # Chinese: bigrams + trigrams (avoids single-character BM25 inflation); keep lone 1-char terms if non-stopword
    for run in CJK_RUN_RE.findall(text):
        n = len(run)
        if n == 1:
            if run not in ZH_STOPWORDS:
                tokens.append(run)
            continue
        for i in range(n - 1):
            bg = run[i : i + 2]
            if bg not in ZH_STOPWORDS:
                tokens.append(bg)
        for i in range(n - 2):
            tokens.append(run[i : i + 3])
    return tokens


def extract_query_hints(query: str) -> tuple[set[int], set[str]]:
    """Extract explicit chapter numbers and section IDs mentioned in a user query."""
    ch_hints: set[int] = set()
    sec_hints: set[str] = set()
    for m in SECTION_HINT_RE.finditer(query):
        sec_str = m.group(2)
        norm = canonicalize_section_id(f"§{sec_str}")
        if norm:
            sec_hints.add(norm)
            ch_hints.add(int(norm[2:4]))
    for m in CHAPTER_HINT_RE.finditer(query):
        num_str = m.group(1) or m.group(2) or m.group(3)
        if num_str:
            num = int(num_str)
            if 1 <= num <= 20:
                ch_hints.add(num)
    return ch_hints, sec_hints


@dataclass
class SearchHit:
    section_id: str
    heading: str
    chapter_num: int
    line_range: str
    rrf_score: float
    bm25_score: float
    cosine_score: float
    snippet: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "section_id": self.section_id,
            "heading": self.heading,
            "chapter_num": self.chapter_num,
            "line_range": self.line_range,
            "rrf_score": round(self.rrf_score, 6),
            "bm25_score": round(self.bm25_score, 4),
            "cosine_score": round(self.cosine_score, 4),
            "snippet": self.snippet,
        }


class HybridRetriever:
    """Deterministic BM25Okapi + Word/Char TF-IDF Cosine + RRF retriever."""

    def __init__(self, corpus: HandbookCorpus, k1: float = 1.5, b: float = 0.75) -> None:
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.sections = corpus.sections
        self.n_docs = len(self.sections)

        # Build BM25 statistics (title boosted 3x so heading matches rank strongly)
        self.doc_tf: list[dict[str, int]] = []
        self.doc_len = np.zeros(self.n_docs, dtype=np.float64)
        df: dict[str, int] = {}
        doc_strings: list[str] = []

        for idx, sec in enumerate(self.sections):
            boosted_text = f"{sec.section_id} {sec.heading} {sec.heading} {sec.heading}\n{sec.text}"
            doc_strings.append(boosted_text)
            toks = tokenize_mixed(boosted_text)
            self.doc_len[idx] = len(toks)
            tf: dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            self.doc_tf.append(tf)
            for t in tf:
                df[t] = df.get(t, 0) + 1

        self.avgdl = float(self.doc_len.mean()) if self.n_docs else 1.0
        self.idf: dict[str, float] = {
            t: math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for t, freq in df.items()
        }

        # Dense-style vector channel 1: mixed word/bigram TF-IDF
        self.word_vec = TfidfVectorizer(
            tokenizer=tokenize_mixed,
            token_pattern=None,
            lowercase=False,
            sublinear_tf=True,
            min_df=1,
        )
        self.word_matrix = self.word_vec.fit_transform(doc_strings)

        # Dense-style vector channel 2: char_wb n-gram TF-IDF (captures Chinese/formula morphology)
        self.char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 4),
            sublinear_tf=True,
            min_df=1,
        )
        self.char_matrix = self.char_vec.fit_transform(doc_strings)

    def _bm25_scores(self, query: str) -> np.ndarray:
        q_toks = tokenize_mixed(query)
        scores = np.zeros(self.n_docs, dtype=np.float64)
        if not q_toks or not self.n_docs:
            return scores
        # Deduplicate query tokens while preserving slight multi-occurrence emphasis
        q_counts: dict[str, int] = {}
        for t in q_toks:
            q_counts[t] = min(q_counts.get(t, 0) + 1, 3)

        for idx, tf in enumerate(self.doc_tf):
            dl = self.doc_len[idx]
            norm_denom_const = self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
            s = 0.0
            for t, qf in q_counts.items():
                freq = tf.get(t, 0)
                if freq == 0:
                    continue
                idf = self.idf.get(t, 0.0)
                s += qf * idf * (freq * (self.k1 + 1.0)) / (freq + norm_denom_const)
            scores[idx] = s
        return scores

    def _cosine_scores(self, query: str) -> np.ndarray:
        if not query.strip() or not self.n_docs:
            return np.zeros(self.n_docs, dtype=np.float64)
        qw = self.word_vec.transform([query])
        qc = self.char_vec.transform([query])
        sw = linear_kernel(qw, self.word_matrix).ravel()
        sc = linear_kernel(qc, self.char_matrix).ravel()
        return 0.65 * sw + 0.35 * sc

    def bm25_search(
        self,
        query: str,
        top_k: int = 5,
        chapter_filter: int | None = None,
    ) -> list[SearchHit]:
        """Pure BM25 search (used by baseline B0)."""
        bm25 = self._bm25_scores(query)
        cos = self._cosine_scores(query)
        order = np.argsort(-bm25, kind="mergesort")
        hits: list[SearchHit] = []
        for idx in order:
            sec = self.sections[int(idx)]
            if chapter_filter is not None and sec.chapter_num != chapter_filter:
                continue
            hits.append(
                SearchHit(
                    section_id=sec.section_id,
                    heading=sec.heading,
                    chapter_num=sec.chapter_num,
                    line_range=sec.line_range,
                    rrf_score=float(bm25[idx]),
                    bm25_score=float(bm25[idx]),
                    cosine_score=float(cos[idx]),
                    snippet=sec.snippet(360),
                )
            )
            if len(hits) >= top_k:
                break
        return hits

    def hybrid_search(
        self,
        query: str,
        top_k: int = 5,
        chapter_filter: int | None = None,
        use_query_hints: bool = True,
        rrf_k: int = 60,
    ) -> list[SearchHit]:
        """BM25 + Word/Char TF-IDF Cosine fused with Reciprocal Rank Fusion."""
        bm25 = self._bm25_scores(query)
        cos = self._cosine_scores(query)

        bm25_rank = np.argsort(-bm25, kind="mergesort")
        cos_rank = np.argsort(-cos, kind="mergesort")

        rrf = np.zeros(self.n_docs, dtype=np.float64)
        for rank, idx in enumerate(bm25_rank, start=1):
            if bm25[idx] > 0:
                rrf[idx] += 1.0 / (rrf_k + rank)
        for rank, idx in enumerate(cos_rank, start=1):
            if cos[idx] > 0:
                rrf[idx] += 1.0 / (rrf_k + rank)

        if use_query_hints:
            ch_hints, sec_hints = extract_query_hints(query)
            for idx, sec in enumerate(self.sections):
                if sec.section_id in sec_hints:
                    rrf[idx] += 0.025
                elif sec.chapter_num in ch_hints and (bm25[idx] > 0 or cos[idx] > 0.03):
                    rrf[idx] += 0.004

        order = np.argsort(-rrf, kind="mergesort")
        hits: list[SearchHit] = []
        for idx in order:
            sec = self.sections[int(idx)]
            if chapter_filter is not None and sec.chapter_num != chapter_filter:
                continue
            hits.append(
                SearchHit(
                    section_id=sec.section_id,
                    heading=sec.heading,
                    chapter_num=sec.chapter_num,
                    line_range=sec.line_range,
                    rrf_score=float(rrf[idx]),
                    bm25_score=float(bm25[idx]),
                    cosine_score=float(cos[idx]),
                    snippet=sec.snippet(420),
                )
            )
            if len(hits) >= top_k:
                break
        return hits


# --- Tool 4: Strict AST-whitelisted safe math calculator ---

def _safe_softmax(values: list[float] | tuple[float, ...]) -> list[float]:
    arr = [float(x) for x in values]
    m = max(arr)
    exps = [math.exp(x - m) for x in arr]
    s = sum(exps)
    return [round(e / s, 6) for e in exps]


def _safe_sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-float(x)))


def _safe_entropy(probs: list[float] | tuple[float, ...]) -> float:
    return -sum(float(p) * math.log2(float(p)) for p in probs if float(p) > 0)


def _safe_bayes(prior: float, sens: float, fpr: float) -> float:
    num = float(prior) * float(sens)
    den = num + (1.0 - float(prior)) * float(fpr)
    return num / den


SAFE_MATH_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "pow": pow,
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "floor": math.floor,
    "ceil": math.ceil,
    "comb": math.comb,
    "factorial": math.factorial,
    "sin": math.sin,
    "cos": math.cos,
    "tanh": math.tanh,
    "softmax": _safe_softmax,
    "sigmoid": _safe_sigmoid,
    "entropy": _safe_entropy,
    "bayes": _safe_bayes,
}

SAFE_MATH_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

ALLOWED_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a**b,
}

ALLOWED_UNARYOPS = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
}


def _eval_ast_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")
    if isinstance(node, ast.Name):
        if node.id in SAFE_MATH_CONSTS:
            return SAFE_MATH_CONSTS[node.id]
        raise ValueError(f"Unknown identifier: {node.id}")
    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in ALLOWED_UNARYOPS:
            raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
        return ALLOWED_UNARYOPS[op_type](_eval_ast_node(node.operand))
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in ALLOWED_BINOPS:
            raise ValueError(f"Unsupported binary operator: {op_type.__name__}")
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if op_type is ast.Pow and isinstance(right, (int, float)) and abs(right) > 1000:
            raise ValueError("Exponent magnitude capped at 1000 for safety")
        return ALLOWED_BINOPS[op_type](left, right)
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_ast_node(el) for el in node.elts]
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in SAFE_MATH_FUNCS:
            raise ValueError("Only whitelisted math functions are permitted")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported in calc_verify")
        args = [_eval_ast_node(a) for a in node.args]
        return SAFE_MATH_FUNCS[node.func.id](*args)
    raise ValueError(f"Disallowed AST expression node: {type(node).__name__}")


def calc_verify(expression: str) -> dict[str, Any]:
    """Safely evaluate a pure mathematical expression via AST whitelist."""
    cleaned = expression.strip().replace("^", "**")
    if not cleaned or len(cleaned) > 240:
        return {"ok": False, "expression": expression, "result": None, "error": "Empty or overly long expression"}
    try:
        tree = ast.parse(cleaned, mode="eval")
        val = _eval_ast_node(tree)
        if isinstance(val, float):
            val = round(val, 6)
        return {"ok": True, "expression": cleaned, "result": val, "error": None}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "expression": cleaned, "result": None, "error": str(exc)}


class HandbookToolkit:
    """Facade exposing the 4 deterministic local tools to the agent."""

    def __init__(self, corpus: HandbookCorpus) -> None:
        self.corpus = corpus
        self.retriever = HybridRetriever(corpus)

    def hybrid_search(
        self,
        query: str,
        top_k: int = 5,
        chapter_filter: int | None = None,
    ) -> list[SearchHit]:
        return self.retriever.hybrid_search(query=query, top_k=top_k, chapter_filter=chapter_filter)

    def bm25_search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        return self.retriever.bm25_search(query=query, top_k=top_k)

    def read_section(self, section_id: str, max_chars: int = 2800) -> dict[str, Any]:
        sec = self.corpus.get(section_id)
        if sec is None:
            return {"exists": False, "section_id": section_id, "error": "Section ID not found in handbook"}
        text = sec.text if len(sec.text) <= max_chars else sec.text[: max_chars - 1] + "…"
        return {
            "exists": True,
            "section_id": sec.section_id,
            "heading": sec.heading,
            "chapter_num": sec.chapter_num,
            "line_range": sec.line_range,
            "file_rel_path": sec.file_rel_path,
            "text": text,
            "section_edges": self.corpus.section_edges.get(sec.section_id, []),
            "chapter_edges": self.corpus.chapter_edges.get(sec.section_id, []),
        }

    def follow_crossref(
        self,
        section_id: str,
        query: str = "",
        max_targets: int = 3,
    ) -> list[SearchHit]:
        """Follow explicit §X.Y and cross-chapter Markdown links one hop from section_id."""
        sec = self.corpus.get(section_id)
        if sec is None:
            return []

        results: list[SearchHit] = []
        seen: set[str] = {sec.section_id}

        # Priority 1: explicit section-level references (§X.Y.Z)
        for target_id in self.corpus.section_edges.get(sec.section_id, []):
            if target_id in seen:
                continue
            target_sec = self.corpus.by_id.get(target_id)
            if target_sec is None:
                continue
            seen.add(target_id)
            results.append(
                SearchHit(
                    section_id=target_sec.section_id,
                    heading=target_sec.heading,
                    chapter_num=target_sec.chapter_num,
                    line_range=target_sec.line_range,
                    rrf_score=0.02,
                    bm25_score=0.0,
                    cosine_score=0.0,
                    snippet=target_sec.snippet(420),
                )
            )
            if len(results) >= max_targets:
                return results

        # Priority 2: explicit cross-chapter links -> pick top substantive section inside target chapter (prefer non-intro/non-summary)
        for target_ch in self.corpus.chapter_edges.get(sec.section_id, []):
            if len(results) >= max_targets:
                break
            q_eff = query.strip() or sec.heading
            ch_hits = self.retriever.hybrid_search(
                query=q_eff, top_k=5, chapter_filter=target_ch, use_query_hints=False
            )
            chosen = None
            for h in ch_hits:
                if h.section_id not in seen and not h.section_id.endswith(("§0", "§summary", "§glossary", "§refs")):
                    chosen = h
                    break
            if chosen is None:
                for h in ch_hits:
                    if h.section_id not in seen:
                        chosen = h
                        break
            if chosen is not None:
                seen.add(chosen.section_id)
                results.append(chosen)

        return results

    @staticmethod
    def calc_verify(expression: str) -> dict[str, Any]:
        return calc_verify(expression)
