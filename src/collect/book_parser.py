from __future__ import annotations

import argparse
import importlib
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from bs4 import BeautifulSoup

from src.collect.openstax_parser import clean_text
from src.llm.client import append_csv_row

EXCLUDED_SECTION_TITLES = {
    "summary",
    "key takeaways",
    "exercises",
    "study questions",
    "references",
    "learning objectives",
    "introduction",
    "index",
    "glossary",
    "lab",
    "labs",
    "for the instructor",
}
# Real markup only: prose may contain "<" and ">" as plain characters.
HTML_MARKUP = re.compile(r"</[a-zA-Z][a-zA-Z0-9]*\s*>|<(?:br|img)\b[^<>]*>")

PIPELINE_STATS_FIELDS = [
    "timestamp",
    "stage",
    "book",
    "in_count",
    "out_count",
    "dropped_short",
    "dropped_excluded_title",
    "dropped_exact",
    "dropped_near_dup",
    "note",
]


def count_words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text or ""))


def is_excluded_section_title(title: str) -> bool:
    norm = re.sub(r"[^a-z0-9\s]+", " ", (title or "").lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    return norm in EXCLUDED_SECTION_TITLES


def strip_forbidden_elements_from_html(html_text: str) -> str:
    """Drop tables, figures and code, then return plain text."""
    soup = BeautifulSoup(html_text, "lxml")
    for tag in soup.find_all(["table", "img", "figure", "svg", "pre", "code"]):
        tag.decompose()
    return soup.get_text(" ")


def scrub_leaked_chapter_text(context: str, introduction: str, summary: str) -> str:
    """Ensure chapter_introduction and chapter_summary do not leak into section context."""
    cleaned_ctx = clean_text(context)
    for leaked in (introduction, summary):
        norm_leaked = clean_text(leaked)
        if not norm_leaked:
            continue
        if norm_leaked in cleaned_ctx:
            cleaned_ctx = clean_text(cleaned_ctx.replace(norm_leaked, " "))
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", norm_leaked) if len(s.strip()) >= 25]
        for sent in sentences:
            if sent in cleaned_ctx:
                cleaned_ctx = clean_text(cleaned_ctx.replace(sent, " "))
    return cleaned_ctx


def normalize_eight_keys(record: dict[str, Any]) -> dict[str, Any]:
    """Guarantee all 8 keys exist with non-missing defaults ('' or [])."""
    raw_paras = record.get("paragraphs")
    if isinstance(raw_paras, list) and raw_paras:
        paragraphs = [
            {
                "context": clean_text(str(p.get("context", ""))),
                "id": str(p.get("id", "")),
            }
            for p in raw_paras
            if isinstance(p, dict)
        ]
    else:
        paragraphs = []

    raw_objs = record.get("chapter_learning_objectives")
    objectives = (
        [clean_text(str(x)) for x in raw_objs if clean_text(str(x))]
        if isinstance(raw_objs, list)
        else []
    )

    raw_bold = record.get("bold_terms")
    bold_terms = (
        [clean_text(str(x)) for x in raw_bold if clean_text(str(x))]
        if isinstance(raw_bold, list)
        else []
    )

    raw_concepts = record.get("chapter_concept")
    concepts = (
        [dict(c) for c in raw_concepts if isinstance(c, dict)]
        if isinstance(raw_concepts, list)
        else []
    )

    return {
        "title": clean_text(str(record.get("title", "") or "")),
        "paragraphs": paragraphs,
        "section_title": clean_text(str(record.get("section_title", "") or "")),
        "chapter_learning_objectives": objectives,
        "chapter_summary": clean_text(str(record.get("chapter_summary", "") or "")),
        "chapter_introduction": clean_text(str(record.get("chapter_introduction", "") or "")),
        "bold_terms": bold_terms,
        "chapter_concept": concepts,
    }


def load_book_adapter(book_name: str) -> Callable[[Path], list[dict[str, Any]]]:
    module_path = f"src.collect.books.{book_name}"
    mod = importlib.import_module(module_path)
    extractor = getattr(mod, "extract_chapters", None)
    if not callable(extractor):
        raise AttributeError(f"Adapter '{module_path}' must define callable extract_chapters(epub_path).")
    return extractor


def verify_epub_readable(epub_path: Path) -> None:
    if not epub_path.exists():
        raise FileNotFoundError(f"Input EPUB not found: {epub_path}")
    with zipfile.ZipFile(epub_path, "r") as zf:
        if not zf.namelist():
            raise ValueError(f"Empty EPUB archive: {epub_path}")


def parse_epub_book(
    book_name: str,
    input_epub: Path,
    output_json: Path,
    min_words: int = 150,
    stats_csv: Path = Path("results/pipeline_stats.csv"),
) -> dict[str, int]:
    verify_epub_readable(input_epub)
    extractor = load_book_adapter(book_name)
    chapters = extractor(input_epub)

    in_count = 0
    dropped_short = 0
    dropped_excluded_title = 0
    out_records: list[dict[str, Any]] = []

    for chap_idx, chap in enumerate(chapters, start=1):
        chap_title = clean_text(str(chap.get("title", "") or ""))
        intro = clean_text(str(chap.get("introduction", "") or ""))
        summary = clean_text(str(chap.get("summary", "") or ""))

        raw_objs = chap.get("objectives", [])
        objectives = (
            [clean_text(str(x)) for x in raw_objs if clean_text(str(x))]
            if isinstance(raw_objs, list)
            else []
        )

        raw_bold = chap.get("bold_terms", [])
        bold_terms = (
            [clean_text(str(x)) for x in raw_bold if clean_text(str(x))]
            if isinstance(raw_bold, list)
            else []
        )

        raw_concepts = chap.get("concepts", [])
        concepts = (
            [dict(c) for c in raw_concepts if isinstance(c, dict)]
            if isinstance(raw_concepts, list)
            else []
        )

        sections = chap.get("sections", [])
        for sec_idx, sec in enumerate(sections, start=1):
            in_count += 1
            sec_title = clean_text(str(sec.get("title", "") or ""))
            if is_excluded_section_title(sec_title):
                dropped_excluded_title += 1
                continue

            raw_text = str(sec.get("text", "") or "")
            if HTML_MARKUP.search(raw_text):
                raw_text = strip_forbidden_elements_from_html(raw_text)

            cleaned_ctx = scrub_leaked_chapter_text(
                context=raw_text,
                introduction=intro,
                summary=summary,
            )

            if count_words(cleaned_ctx) < min_words:
                dropped_short += 1
                continue

            item = normalize_eight_keys(
                {
                    "title": chap_title,
                    "paragraphs": [
                        {
                            "context": cleaned_ctx,
                            "id": f"{book_name}_c{chap_idx:02d}_s{sec_idx:02d}",
                        }
                    ],
                    "section_title": sec_title,
                    "chapter_learning_objectives": objectives,
                    "chapter_summary": summary,
                    "chapter_introduction": intro,
                    "bold_terms": bold_terms,
                    "chapter_concept": concepts,
                }
            )
            out_records.append(item)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps({"data": out_records}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    out_count = len(out_records)
    append_csv_row(
        stats_csv,
        PIPELINE_STATS_FIELDS,
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "stage": "epub_parse",
            "book": book_name,
            "in_count": in_count,
            "out_count": out_count,
            "dropped_short": dropped_short,
            "dropped_excluded_title": dropped_excluded_title,
            "dropped_exact": 0,
            "dropped_near_dup": 0,
            "note": f"min_words={min_words};out={output_json}",
        },
    )

    print(
        f"EPUB parse [{book_name}]: in={in_count}, out={out_count}, "
        f"dropped_short={dropped_short}, dropped_excluded_title={dropped_excluded_title} -> {output_json}"
    )
    return {
        "in_count": in_count,
        "out_count": out_count,
        "dropped_short": dropped_short,
        "dropped_excluded_title": dropped_excluded_title,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Universal EPUB book parser for Book2Dial.")
    parser.add_argument("--book", required=True, type=str, help="Book adapter name under src/collect/books/")
    parser.add_argument("--input", required=True, type=Path, help="Path to input .epub file")
    parser.add_argument("--output", required=True, type=Path, help="Path to output JSON file")
    parser.add_argument("--min-words", type=int, default=150, help="Minimum word count per section")
    parser.add_argument("--stats-csv", type=Path, default=Path("results/pipeline_stats.csv"))
    args = parser.parse_args()

    parse_epub_book(
        book_name=args.book,
        input_epub=args.input,
        output_json=args.output,
        min_words=args.min_words,
        stats_csv=args.stats_csv,
    )


if __name__ == "__main__":
    main()
