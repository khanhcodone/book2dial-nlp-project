"""Let an LLM write the chapter parts that a textbook lacks: objectives, introduction, summary, key terms.

The student of the Persona method sees these parts, but not the section that the dialogue is about
(``persona_prompts.py``). The group decided to generate the missing parts and to say so in the report.
Run this after ``dedup`` and before ``generate_dialogs``:

    python -m src.collect.fill_chapter_parts --input data/raw_books/<book>_dedup.json \
        --book <book> --epub <book>.epub --output data/group/raw/<book>_filled.json \
        --model google/gemma-4-31b-it --dry-run

Every section gets its own call with the text of the whole chapter except that section and the sentences that
the chapter repeats from it. A part made from the section itself would show the student the answers. The chapter
text comes from the EPUB, because ``--input`` no longer holds the short sections. Parts that the book has are
never changed.

The output holds the same sections in the same order. ``llm_parts`` names the generated fields of a section,
and ``generate_dialogs`` copies it to ``generator``, so the dataset shows what an LLM wrote. A part stays
empty when the rest of the chapter is too short to write it from.

This costs money. Check the size of the run with ``--dry-run`` (no API call), then try ``--limit 3`` and read
the result. Finished calls are cached, so a second run only pays for the rest.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path

from src.annotate.llm_judge import REASONING, ask, fill
from src.collect.book_parser import (
    HTML_MARKUP, PIPELINE_STATS_FIELDS, count_words, is_excluded_section_title, load_book_adapter,
    strip_forbidden_elements_from_html,
)
from src.collect.dedup import normalize_for_dedup, word_shingles
from src.collect.openstax_parser import clean_text
from src.llm.client import LLMClient, append_csv_row

PROMPT_VERSION = "chapter_parts_v1"
PROMPT_FILE = Path(__file__).resolve().parents[2] / "prompts" / PROMPT_VERSION / "parts.txt"
PARTS = {  # key in the LLM output -> field of the textbook JSON
    "learning_objectives": "chapter_learning_objectives",
    "introduction": "chapter_introduction",
    "summary": "chapter_summary",
    "key_terms": "bold_terms",
}
MAX_TOKENS = 2000
MIN_SOURCE_WORDS = 150  # no part is written from less text than this
SAME_TEXT = 0.2  # share of common 5-word sequences from which two sections count as the same text
REPEATED_WORDS = 8  # a sentence with this many words in a row from the section counts as repeated
MANY_TERMS = 40  # the paper's books have at most 37 terms per chapter
SENTENCE_END = re.compile(r"(?<=[.!?:])\s+")
LIST_MARK = re.compile(r"^(?:\d+[.)]|[-*•])\s+")
PART_LINE = re.compile(r'- "(\w+)":')


def read_chapters(book: str, epub: Path) -> list[dict]:
    """Return every chapter as ``{title, sections}``, with all sections except exercises and the like."""
    chapters = []
    for chapter in load_book_adapter(book)(epub):
        sections = []
        for section in chapter["sections"]:
            raw = section.get("text") or ""
            text = clean_text(strip_forbidden_elements_from_html(raw) if HTML_MARKUP.search(raw) else raw)
            title = clean_text(section.get("title"))
            if text and not is_excluded_section_title(title):
                sections.append({"title": title, "text": text, "shingles": word_shingles(text)})
        chapters.append({"title": clean_text(chapter["title"]), "sections": sections})
    return chapters


def rest_of_chapter(section: dict, chapters: list[dict]) -> list[dict]:
    """Return the other sections of the chapter as ``{title, text}``, without any text of ``section``.

    Sections are compared by their text, not by id or title, so this also works when ``section`` was merged
    from several short ones. Sentences that the chapter repeats are left out too: many books print a definition
    in its section and again in the key terms.
    """
    context = section["paragraphs"][0]["context"]
    own, own_sequences = word_shingles(context), word_shingles(context, REPEATED_WORDS)
    shared = [sum(len(own & part["shingles"]) for part in chapter["sections"]) for chapter in chapters]
    best = max(range(len(chapters)), key=shared.__getitem__)
    if shared[best] < len(own) / 2:
        raise ValueError(f"section {section['section_title']!r} is not in the EPUB, was --input made from this book?")
    rest = []
    for part in chapters[best]["sections"]:
        if len(own & part["shingles"]) >= SAME_TEXT * min(len(own), len(part["shingles"])):
            continue
        text = " ".join(sentence for sentence in SENTENCE_END.split(part["text"])
                        if not own_sequences & word_shingles(sentence, REPEATED_WORDS))
        if text:
            rest.append({"title": part["title"], "text": text})
    return rest


def build_prompt(template: str, title: str, text: str, names: list[str]) -> str:
    """Fill the template and leave out the lines of the parts that the book already has."""
    lines = [line for line in template.splitlines()
             if not (match := PART_LINE.match(line)) or match[1] in names]
    return fill("\n".join(lines), chapter_title=title, chapter_text=text)


def clean_items(value, name: str) -> list[str]:
    """Return the items of a list part without numbering, Markdown and repeated items."""
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{name} is not a list of strings")
    items = {}
    for item in value:
        item = LIST_MARK.sub("", clean_text(item.replace("**", ""))).rstrip(" .;")
        if item:
            items.setdefault(item.lower(), item)
    return list(items.values())


def parse_parts(output: str, names: list[str], source: str) -> dict:
    """Return the parts in the LLM output; raise ValueError when one of them cannot be used."""
    try:
        found = json.loads(output[output.find("{"):output.rfind("}") + 1])
    except ValueError as error:
        raise ValueError("not a JSON object") from error
    if missing := [name for name in names if name not in found]:
        raise ValueError(f"missing keys: {', '.join(missing)}")
    parts = {}
    for name in names:
        if name in ("introduction", "summary"):
            if not isinstance(found[name], str):
                raise ValueError(f"{name} is not a string")
            parts[name] = clean_text(found[name].replace("**", ""))
            if not 30 <= count_words(parts[name]) <= 250:
                raise ValueError(f"{name} has {count_words(parts[name])} words")
        else:
            parts[name] = clean_items(found[name], name)
            if name == "key_terms":  # a term that the chapter does not contain is made up
                words = f" {normalize_for_dedup(source)} "
                parts[name] = [term for term in parts[name] if f" {normalize_for_dedup(term)} " in words]
            if not 2 <= len(parts[name]) <= 20:
                raise ValueError(f"{name} has {len(parts[name])} usable items")
    return parts


def print_counts(sections: list[dict]) -> dict[str, dict[str, int]]:
    """Print where every part comes from. These are the numbers for the report."""
    counts = {}
    print(f"{'part':<30}{'book':>6}{'LLM':>6}{'empty':>7}")
    for field in PARTS.values():
        llm = sum(field in section.get("llm_parts", {}).get("fields", []) for section in sections)
        empty = sum(not section[field] for section in sections)
        counts[field] = {"book": len(sections) - llm - empty, "llm": llm, "empty": empty}
        print(f"{field:<30}{counts[field]['book']:>6}{llm:>6}{empty:>7}")
    return counts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True, help="textbook JSON, the output of dedup")
    parser.add_argument("--book", required=True, help="adapter name under src/collect/books/")
    parser.add_argument("--epub", type=Path, required=True, help="the EPUB that --input was made from")
    parser.add_argument("--output", type=Path, required=True, help="textbook JSON with the generated parts")
    parser.add_argument("--model", required=True, help="model id")
    parser.add_argument("--provider", help="OpenRouter provider slug, so that every call uses the same host")
    parser.add_argument("--reasoning", choices=REASONING, default="off", help="thinking mode (default off)")
    parser.add_argument("--limit", type=int, help="use only the first N sections; the output holds only these")
    parser.add_argument("--workers", type=int, default=4, help="parallel calls (default 4)")
    parser.add_argument("--cache-dir", default="cache/llm")
    parser.add_argument("--log", default="results/llm_calls.csv", help="per-call CSV log")
    parser.add_argument("--stats-csv", default="results/pipeline_stats.csv")
    parser.add_argument("--dry-run", action="store_true",
                        help="show the first prompt and the size of the run, then stop")
    args = parser.parse_args(argv)
    if args.output.resolve() == args.input.resolve():
        parser.error("--output must be another file than --input")

    sections = json.loads(args.input.read_text(encoding="utf-8"))["data"][:args.limit]
    chapters = read_chapters(args.book, args.epub)
    template = PROMPT_FILE.read_text(encoding="utf-8")
    jobs, too_short = [], []
    for section in sections:
        names = [name for name, field in PARTS.items() if not section[field]]
        if not names:
            continue
        rest = rest_of_chapter(section, chapters)
        if sum(count_words(part["text"]) for part in rest) < MIN_SOURCE_WORDS:
            too_short.append(section["section_title"])
            continue
        text = "\n\n".join(f"{part['title']}\n{part['text']}" for part in rest)
        jobs.append((section, names, text, build_prompt(template, section["title"], text, names)))

    for title in too_short:
        print(f"{title}: parts stay empty, the rest of the chapter has fewer than {MIN_SOURCE_WORDS} words")
    if many := sum(len(section["bold_terms"]) > MANY_TERMS for section in sections):
        print(f"{many} sections have more than {MANY_TERMS} bold terms. If the book prints ordinary phrases in bold, "
              f"return an empty list from src/collect/books/{args.book}.py, so that the LLM picks the key terms.")
    if args.dry_run:
        if jobs:
            first = jobs[0][3]
            print(first if len(first) < 4000 else f"{first[:1500]}\n[...]\n{first[-1800:]}")
        print_counts(sections)
        print(f"{len(jobs)} calls, about {sum(len(prompt) for *_, prompt in jobs) // 4} input tokens (characters / 4)")
        return 0

    if jobs:
        client = LLMClient(model=args.model, provider=args.provider, reasoning=REASONING[args.reasoning],
                           cache_dir=args.cache_dir, log_path=args.log)

        def write_parts(job):
            _, names, text, prompt = job
            return ask(client, prompt, lambda output: parse_parts(output, names, text), MAX_TOKENS)

        with ThreadPoolExecutor(args.workers) as pool:
            results = list(pool.map(write_parts, jobs))
        stats = client.stats()
        print(f"API calls: {stats['api_calls']}, cached: {stats['cached']}, cost: {stats['cost_usd']:.4f} USD")
        failed = [(job[0]["section_title"], error) for job, (_, error, _) in zip(jobs, results) if error]
        if failed:
            for title, error in failed:
                print(f"{title}: FAILED, {error[:200]}")
            print(f"{len(failed)} of {len(jobs)} sections failed, nothing was written. Run the command again: "
                  "it only pays for the sections that failed.")
            return 1
        for (section, names, _, _), (parts, _, _) in zip(jobs, results):
            section.update({PARTS[name]: parts[name] for name in names})
            section["llm_parts"] = {"fields": [PARTS[name] for name in names], "model": args.model,
                                    "provider": args.provider or "any", "prompt_version": PROMPT_VERSION,
                                    "date": date.today().isoformat()}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"data": sections}, indent=2, ensure_ascii=False), encoding="utf-8")
    counts = print_counts(sections)
    append_csv_row(args.stats_csv, PIPELINE_STATS_FIELDS, {
        "timestamp": datetime.now(timezone.utc).isoformat(), "stage": "fill_chapter_parts", "book": args.book,
        "in_count": len(sections), "out_count": len(sections), "dropped_short": 0, "dropped_excluded_title": 0,
        "dropped_exact": 0, "dropped_near_dup": 0,
        "note": f"model={args.model};prompt={PROMPT_VERSION};parts={json.dumps(counts)};out={args.output}"})
    print(f"{len(sections)} sections -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
