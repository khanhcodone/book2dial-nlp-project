"""Adapter for "Applied Artificial Intelligence: From Fundamentals to Real-World AI Systems"."""
from __future__ import annotations

import re
import warnings
import zipfile
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning

from src.collect.books.is_business import (
    SKIP_SECTION_TITLES,
    _block_text,
    _bold_terms,
    _extract_heading_label,
    _pop_chapter_title,
    _pop_objectives,
    _resolve_spine_docs,
    _strip_noise,
)
from src.collect.openstax_parser import clean_text

PRESSBOOKS_NOTE_RE = re.compile(
    r"One or more interactive elements has been excluded from this version\.?",
    re.I,
)
MIN_MERGED_SECTION_WORDS = 120


def _word_count(text: str) -> int:
    return len(text.split())


def _chapter_title_from_doc(body: Tag, member_path: str) -> str:
    title = _pop_chapter_title(body)
    if title:
        return title
    for tag in body.find_all(["h1", "h2"]):
        txt = clean_text(tag.get_text(" ", strip=True))
        if txt:
            tag.decompose()
            return txt
    stem = Path(member_path).stem
    return re.sub(r"^chapter-\d+-", "", stem).replace("-", " ").title()


def _merge_short_sections(sections: list[dict[str, str]]) -> list[dict[str, str]]:
    merged: list[dict[str, str]] = []
    for sec in sections:
        if merged and _word_count(sec["text"]) < MIN_MERGED_SECTION_WORDS:
            merged[-1]["text"] = f"{merged[-1]['text']}\n\n{sec['text']}".strip()
        else:
            merged.append(dict(sec))
    return merged


def _parse_chapter_html(html_bytes: bytes, member_path: str) -> dict[str, Any] | None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html_bytes, "lxml")
    body = soup.body or soup

    chapter_title = _chapter_title_from_doc(body, member_path)
    if not chapter_title:
        return None

    _strip_noise(body)
    objectives = _pop_objectives(body)

    introduction_parts: list[str] = []
    summary_parts: list[str] = []
    bold_terms: dict[str, str] = {}
    sections: list[dict[str, str]] = []
    mode = "section"
    skip_level = 0
    section_title = chapter_title
    section_parts: list[str] = []

    def flush_section() -> None:
        if section_parts:
            sections.append({"title": section_title, "text": "\n\n".join(section_parts)})
            section_parts.clear()

    for el in body.find_all(["h1", "h2", "h3", "p", "li"]):
        if el.name in ("h1", "h2", "h3"):
            label = _extract_heading_label(el)
            if not label:
                continue
            level = int(el.name[1])
            if mode == "skip" and level > skip_level:
                continue
            flush_section()
            norm_label = re.sub(r"[^a-z0-9\s]+", "", label.lower()).strip()
            if norm_label == "introduction":
                mode = "introduction"
            elif norm_label in ("summary", "key takeaways"):
                mode = "summary"
            elif norm_label in SKIP_SECTION_TITLES:
                mode = "skip"
                skip_level = level
            else:
                mode = "section"
                section_title = label
            continue

        if mode == "skip":
            continue
        txt = clean_text(PRESSBOOKS_NOTE_RE.sub("", _block_text(el)).strip())
        if not txt:
            continue
        if mode == "introduction":
            introduction_parts.append(txt)
        elif mode == "summary":
            summary_parts.append(txt)
        else:
            section_parts.append(txt)
        for term in _bold_terms(el):
            bold_terms.setdefault(term.lower(), term)

    flush_section()
    sections = _merge_short_sections(sections)

    return {
        "title": chapter_title,
        "objectives": objectives,
        "introduction": "\n\n".join(introduction_parts),
        "summary": "\n\n".join(summary_parts),
        "bold_terms": list(bold_terms.values()),
        "concepts": [],
        "sections": sections,
    }


def extract_chapters(epub_path: Path) -> list[dict[str, Any]]:
    chapters: list[dict[str, Any]] = []
    with zipfile.ZipFile(epub_path, "r") as zf:
        for member_path, _ in _resolve_spine_docs(zf):
            name = posixpath_name = member_path.rsplit("/", 1)[-1]
            if not name.startswith("chapter-"):
                continue
            chap = _parse_chapter_html(zf.read(member_path), member_path)
            if chap is not None and chap["sections"]:
                chapters.append(chap)
    if not chapters:
        raise ValueError(f"No chapter-*.xhtml documents found in {epub_path}.")
    return chapters