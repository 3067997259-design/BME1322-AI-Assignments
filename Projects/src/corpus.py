"""Structured Markdown parser and cross-reference graph builder for BME1322 handbook."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

HEADING_RE = re.compile(r"^(#{2,3})\s+(.+?)\s*$")
NUM_HEADING_RE = re.compile(r"^(\d+\.\d+(?:\.\d+)?)\s*(.*)$")
MD_CHAPTER_LINK_RE = re.compile(r"\(\.\./ch(\d{2})-[^)]+/chapter-(\d{2})\.md(?:#[^)]*)?\)")
SECTION_REF_RE = re.compile(r"§\s*(\d+\.\d+(?:\.\d+)?)")
CHAPTER_MENTION_RE = re.compile(r"第\s*(\d{1,2})\s*章")
CITATION_EXTRACT_RE = re.compile(
    r"\[(?:ch)?(\d{1,2})\s*[§#]?\s*(\d+\.\d+(?:\.\d+)?|summary|glossary|intro|0)\]",
    re.IGNORECASE,
)
FORMULA_BLOCK_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)


@dataclass
class SectionChunk:
    """One structured section from the BME1322 handbook."""

    section_id: str  # e.g. "ch08 §8.1.1"
    chapter_num: int
    chapter_dir: str
    chapter_title: str
    heading: str
    level: int  # 0=intro, 2=H2, 3=H3
    parent_id: str | None
    file_rel_path: str
    start_line: int
    end_line: int
    text: str
    formulas: list[str] = field(default_factory=list)
    explicit_section_refs: list[str] = field(default_factory=list)
    explicit_chapter_refs: list[int] = field(default_factory=list)

    @property
    def citation_tag(self) -> str:
        return f"[{self.section_id}]"

    @property
    def line_range(self) -> str:
        return f"L{self.start_line}-L{self.end_line}"

    def snippet(self, max_chars: int = 500) -> str:
        clean = re.sub(r"\s+", " ", self.text).strip()
        if len(clean) <= max_chars:
            return clean
        return clean[: max_chars - 1].rstrip() + "…"


def canonicalize_section_id(raw: str) -> str | None:
    """Normalize diverse citation strings to canonical 'chXX §X.Y(.Z)' format."""
    if not raw:
        return None
    s = raw.strip().strip("[]()（） ")
    # Pattern 1: explicit chXX + §/space + number or special tag (chapter >= 1)
    m = re.match(
        r"^(?:ch)?(\d{1,2})\s*[§#:\-\s]\s*(?:§\s*)?(\d+\.\d+(?:\.\d+)?|summary|glossary|refs|0)$",
        s,
        re.IGNORECASE,
    )
    if m:
        ch = int(m.group(1))
        if ch < 1 or ch > 99:
            return None
        sec = m.group(2).lower()
        return f"ch{ch:02d} §{sec}"
    # Pattern 2: explicit §8.1.1 (require leading § so plain decimals like 0.67 are never matched)
    m2 = re.match(r"^§\s*(\d{1,2})\.(\d{1,2}(?:\.\d{1,2})?)$", s)
    if m2:
        ch = int(m2.group(1))
        if ch < 1 or ch > 99:
            return None
        return f"ch{ch:02d} §{ch}.{m2.group(2)}"
    return None


def extract_citations_from_text(text: str) -> list[str]:
    """Extract all bracketed citations like [ch08 §8.1.1] from generated text."""
    found: list[str] = []
    seen: set[str] = set()
    # Match [...] containing 'ch' or '§' so numeric vectors like [0.67, 0.33] are ignored
    for bracket in re.findall(r"\[([^\[\]\n]{3,50})\]", text):
        if "§" not in bracket and "ch" not in bracket.lower():
            continue
        for part in re.split(r"[,;、，；]+", bracket):
            cand = canonicalize_section_id(part)
            if cand and cand not in seen:
                seen.add(cand)
                found.append(cand)
    return found


def _chapter_title_from_dir(ch_num: int, ch_dir: str) -> str:
    slug = re.sub(r"^ch\d{2}-", "", ch_dir).replace("-", " ").strip()
    return f"Chapter {ch_num:02d} ({slug})"


class HandbookCorpus:
    """In-memory structured handbook index with cross-reference graph."""

    def __init__(self, handbook_dir: Path) -> None:
        self.handbook_dir = Path(handbook_dir).resolve()
        self.sections: list[SectionChunk] = []
        self.by_id: dict[str, SectionChunk] = {}
        self.by_chapter: dict[int, list[SectionChunk]] = {}
        # Adjacency: section_id -> deduplicated target section_ids (explicit § refs)
        self.section_edges: dict[str, list[str]] = {}
        # Chapter-level links: section_id -> deduplicated target chapter nums (other chapters)
        self.chapter_edges: dict[str, list[int]] = {}
        self._load()

    def _load(self) -> None:
        chapters_root = self.handbook_dir / "chapters"
        if not chapters_root.is_dir():
            raise FileNotFoundError(f"Missing chapters directory at {chapters_root}")

        chapter_dirs = sorted(
            p for p in chapters_root.iterdir() if p.is_dir() and re.match(r"^ch\d{2}-", p.name)
        )
        for ch_dir in chapter_dirs:
            ch_num = int(ch_dir.name[2:4])
            md_files = sorted(ch_dir.glob("chapter-*.md"))
            if not md_files:
                continue
            md_path = md_files[0]
            self._parse_chapter(ch_num, ch_dir.name, md_path)

        # Build resolved cross-reference graph
        for sec in self.sections:
            resolved_secs: list[str] = []
            for ref in sec.explicit_section_refs:
                if ref != sec.section_id and ref in self.by_id and ref not in resolved_secs:
                    resolved_secs.append(ref)
            self.section_edges[sec.section_id] = resolved_secs

            resolved_chs: list[int] = []
            for ch in sec.explicit_chapter_refs:
                if ch != sec.chapter_num and ch in self.by_chapter and ch not in resolved_chs:
                    resolved_chs.append(ch)
            self.chapter_edges[sec.section_id] = resolved_chs

    def _parse_chapter(self, ch_num: int, ch_dir_name: str, md_path: Path) -> None:
        raw_lines = md_path.read_text(encoding="utf-8").splitlines()
        rel_path = md_path.relative_to(self.handbook_dir).as_posix()
        ch_title = _chapter_title_from_dir(ch_num, ch_dir_name)

        # Split lines into logical sections; merge unnumbered "### 小结" into parent section.
        blocks: list[dict] = []
        current: dict = {
            "section_id": f"ch{ch_num:02d} §0",
            "heading": f"第{ch_num}章 导言",
            "level": 0,
            "parent_id": None,
            "start_line": 1,
            "lines": [],
        }
        current_h2_id: str | None = None
        special_counter: dict[str, int] = {}

        for idx, line in enumerate(raw_lines, start=1):
            m = HEADING_RE.match(line)
            if not m:
                current["lines"].append(line)
                continue

            hashes, title_text = m.group(1), m.group(2).strip()
            level = len(hashes)
            num_m = NUM_HEADING_RE.match(title_text)

            # Merge unnumbered "### 小结" directly into the active section so summaries stay attached.
            if level == 3 and not num_m and title_text.replace(" ", "") in {"小结", "本节小结"}:
                current["lines"].append(line)
                continue

            # Flush previous block if it has non-whitespace content
            if "".join(current["lines"]).strip():
                current["end_line"] = idx - 1
                blocks.append(current)

            if num_m:
                sec_num = num_m.group(1)
                sec_id = f"ch{ch_num:02d} §{sec_num}"
                if level == 2:
                    current_h2_id = sec_id
                    parent_id = None
                else:
                    parent_id = current_h2_id
            else:
                # Special unnumbered heading such as "## 本章小结" or "### 术语表"
                if "小结" in title_text:
                    tag = "summary"
                elif "术语" in title_text:
                    tag = "glossary"
                elif "扩展" in title_text or "参考" in title_text:
                    tag = "refs"
                else:
                    tag = f"extra{special_counter.get('extra', 0) + 1}"
                    special_counter["extra"] = special_counter.get("extra", 0) + 1
                if f"ch{ch_num:02d} §{tag}" in {b["section_id"] for b in blocks}:
                    special_counter[tag] = special_counter.get(tag, 1) + 1
                    tag = f"{tag}{special_counter[tag]}"
                sec_id = f"ch{ch_num:02d} §{tag}"
                if level == 2:
                    current_h2_id = sec_id
                    parent_id = None
                else:
                    parent_id = current_h2_id

            current = {
                "section_id": sec_id,
                "heading": title_text,
                "level": level,
                "parent_id": parent_id,
                "start_line": idx,
                "lines": [line],
            }

        if "".join(current["lines"]).strip():
            current["end_line"] = len(raw_lines)
            blocks.append(current)

        # Deduplicate IDs just in case a chapter repeats a heading number
        seen_ids: dict[str, int] = {}
        for blk in blocks:
            sid = blk["section_id"]
            if sid in self.by_id or sid in seen_ids:
                seen_ids[sid] = seen_ids.get(sid, 1) + 1
                sid = f"{sid}_{seen_ids[sid]}"
            text = "\n".join(blk["lines"]).strip()
            formulas = [f.strip() for f in FORMULA_BLOCK_RE.findall(text)]

            sec_refs: list[str] = []
            for raw_sec in SECTION_REF_RE.findall(text):
                norm = canonicalize_section_id(f"§{raw_sec}")
                if norm and norm not in sec_refs:
                    sec_refs.append(norm)

            ch_refs: list[int] = []
            for m_ch in MD_CHAPTER_LINK_RE.findall(text):
                target_ch = int(m_ch[0])
                if target_ch != ch_num and target_ch not in ch_refs:
                    ch_refs.append(target_ch)
            for raw_ch in CHAPTER_MENTION_RE.findall(text):
                target_ch = int(raw_ch)
                if 1 <= target_ch <= 20 and target_ch != ch_num and target_ch not in ch_refs:
                    ch_refs.append(target_ch)

            chunk = SectionChunk(
                section_id=sid,
                chapter_num=ch_num,
                chapter_dir=ch_dir_name,
                chapter_title=ch_title,
                heading=blk["heading"],
                level=blk["level"],
                parent_id=blk["parent_id"],
                file_rel_path=rel_path,
                start_line=blk["start_line"],
                end_line=blk["end_line"],
                text=text,
                formulas=formulas,
                explicit_section_refs=sec_refs,
                explicit_chapter_refs=ch_refs,
            )
            self.sections.append(chunk)
            self.by_id[sid] = chunk
            self.by_chapter.setdefault(ch_num, []).append(chunk)

    def stats(self) -> dict[str, int]:
        total_chars = sum(len(s.text) for s in self.sections)
        total_sec_edges = sum(len(v) for v in self.section_edges.values())
        total_ch_edges = sum(len(v) for v in self.chapter_edges.values())
        return {
            "chapters": len(self.by_chapter),
            "sections": len(self.sections),
            "total_chars": total_chars,
            "section_edges": total_sec_edges,
            "chapter_edges": total_ch_edges,
        }

    def get(self, section_id: str) -> SectionChunk | None:
        norm = canonicalize_section_id(section_id) or section_id.strip()
        return self.by_id.get(norm)
