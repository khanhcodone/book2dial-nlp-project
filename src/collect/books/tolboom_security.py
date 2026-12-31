"""Adapter for Tolboom's Computer Systems Security (single-file heading split)."""

from __future__ import annotations

import re

SOURCE_METADATA = {
    "book": "Computer Systems Security",
    "author": "Tolboom",
    "license": "CC BY-NC-SA",
    "url": "",
}

HEADING_PATTERN = re.compile(r"^(?:Chapter\s+\d+\b.*|\d+(?:\.\d+)*\s+[A-Z].*)$")


def split_by_headings(text: str, pattern: re.Pattern[str] = HEADING_PATTERN) -> list[dict]:
    """Split a single-file textbook into chapter-like sections by headings."""
    sections: list[dict] = []
    current_title = "Front Matter"
    current_lines: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if pattern.match(line):
            if current_lines:
                sections.append({"section_title": current_title, "lines": current_lines})
            current_title = line
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        sections.append({"section_title": current_title, "lines": current_lines})

    return sections


def build_sections(text: str, book_id: str = "tolboom_security") -> list[dict]:
    """Map split headings into the expected section schema with empty defaults."""
    raw_sections = split_by_headings(text)
    records: list[dict] = []

    for idx, sec in enumerate(raw_sections, start=1):
        paragraphs = [
            {"id": f"{book_id}_s{idx}_p{p_idx}", "context": para}
            for p_idx, para in enumerate(sec["lines"], start=1)
        ]
        records.append(
            {
                "title": SOURCE_METADATA["book"],
                "section_title": sec["section_title"],
                "paragraphs": paragraphs,
                "chapter_learning_objectives": [],
                "chapter_summary": "",
                "chapter_introduction": "",
                "bold_terms": [],
                "chapter_concept": [],
                "source": dict(SOURCE_METADATA),
            }
        )

    return records