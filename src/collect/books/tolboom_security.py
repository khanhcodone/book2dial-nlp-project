"""Adapter for Tolboom's Computer Systems Security (single-file heading split)."""

from __future__ import annotations

import re

SOURCE_METADATA = {
    "book": "Computer Systems Security",
    "author": "Tolboom",
    "license": "CC BY-NC-SA",
    "url": "",  # Fill official Tolboom source URL before opening PR.
}

HEADING_PATTERN = re.compile(r"^(?:Chapter\s+\d+\b.*|\d+(?:\.\d+)*\s+[A-Z].*)$")


def split_by_headings(text: str, pattern: re.Pattern[str] = HEADING_PATTERN) -> list[dict]:
    """Split a single-file textbook into sections by headings and merge wrapped lines."""
    sections: list[dict] = []
    current_title = "Front Matter"
    paragraphs: list[str] = []
    buf: list[str] = []

    def flush_paragraph() -> None:
        if buf:
            paragraphs.append(" ".join(buf))
            buf.clear()

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            flush_paragraph()
            continue
        if pattern.match(line):
            flush_paragraph()
            if paragraphs:
                sections.append({"section_title": current_title, "paragraphs": paragraphs})
            current_title = line
            paragraphs = []
        else:
            buf.append(line)

    flush_paragraph()
    if paragraphs:
        sections.append({"section_title": current_title, "paragraphs": paragraphs})

    return sections


def build_sections(text: str, book_id: str = "tolboom_security") -> tuple[list[dict], dict]:
    """Map split headings into the expected section schema and return basic stats."""
    raw_lines = [line for line in text.splitlines() if line.strip()]
    raw_sections = split_by_headings(text)
    records: list[dict] = []
    total_paragraphs = 0

    for idx, sec in enumerate(raw_sections, start=1):
        paras = [
            {"id": f"{book_id}_s{idx}_p{p_idx}", "context": para}
            for p_idx, para in enumerate(sec["paragraphs"], start=1)
        ]
        total_paragraphs += len(paras)
        records.append(
            {
                "title": SOURCE_METADATA["book"],
                "section_title": sec["section_title"],
                "paragraphs": paras,
                "chapter_learning_objectives": [],
                "chapter_summary": "",
                "chapter_introduction": "",
                "bold_terms": [],
                "chapter_concept": [],
                "source": dict(SOURCE_METADATA),
            }
        )

    stats = {
        "sections_out": len(records),
        "non_empty_lines_in": len(raw_lines),
        "paragraphs_out": total_paragraphs,
    }
    return records, stats
