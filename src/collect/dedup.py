from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from src.collect.book_parser import PIPELINE_STATS_FIELDS
from src.llm.client import append_csv_row


def normalize_for_dedup(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def text_hash(text: str) -> str:
    return hashlib.sha256(normalize_for_dedup(text).encode("utf-8")).hexdigest()


def word_shingles(text: str, n: int = 5) -> set[tuple[str, ...]]:
    norm = normalize_for_dedup(text)
    if not norm:
        return set()
    words = norm.split()
    if len(words) < n:
        return {tuple(words)}
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def jaccard_similarity(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    union = len(a) + len(b) - inter
    return inter / union if union else 0.0


def _extract_contexts_from_json_file(json_file: Path) -> list[str]:
    contexts: list[str] = []
    content = json.loads(json_file.read_text(encoding="utf-8"))
    rows = content if isinstance(content, list) else content.get("data", [])
    if not isinstance(rows, list):
        return contexts
    for sec in rows:
        if not isinstance(sec, dict):
            continue
        paras = sec.get("paragraphs", [])
        if paras and isinstance(paras[0], dict) and paras[0].get("context"):
            contexts.append(str(paras[0]["context"]))
        elif sec.get("context"):
            contexts.append(str(sec["context"]))
    return contexts


def collect_existing_corpus(
    textbook_dir: Path,
    generated_dir: Path,
    extra_book_dirs: list[Path] | None = None,
    exclude_files: tuple[Path, ...] = (),
) -> tuple[set[str], list[set[tuple[str, ...]]]]:
    """Read the reference contexts, skipping ``exclude_files`` (the file being deduplicated)."""
    excluded = {path.resolve() for path in exclude_files}
    hashes: set[str] = set()
    shingle_sets: list[set[tuple[str, ...]]] = []

    dirs_to_scan = [textbook_dir] + list(extra_book_dirs or [])
    for bdir in dirs_to_scan:
        if not bdir or not bdir.exists():
            continue
        for json_file in sorted(bdir.glob("*.json")):
            if json_file.resolve() in excluded:
                continue
            try:
                for ctx in _extract_contexts_from_json_file(json_file):
                    h = text_hash(ctx)
                    if h:
                        hashes.add(h)
                    sh = word_shingles(ctx, n=5)
                    if sh:
                        shingle_sets.append(sh)
            except (OSError, ValueError, AttributeError) as error:
                raise ValueError(f"Cannot read reference file {json_file}: {error}") from error

    if generated_dir.exists():
        for jsonl_file in sorted(generated_dir.glob("*.jsonl")):
            try:
                for line in jsonl_file.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    ctx = row.get("context")
                    if ctx:
                        h = text_hash(str(ctx))
                        if h:
                            hashes.add(h)
                        sh = word_shingles(str(ctx), n=5)
                        if sh:
                            shingle_sets.append(sh)
            except (OSError, ValueError, AttributeError) as error:
                raise ValueError(f"Cannot read reference file {jsonl_file}: {error}") from error

    return hashes, shingle_sets


def deduplicate_sections(
    input_json: Path,
    output_json: Path,
    textbook_dir: Path,
    generated_dir: Path,
    threshold: float = 0.8,
    book_name: str = "book",
    stats_csv: Path = Path("results/pipeline_stats.csv"),
    extra_book_dirs: list[Path] | None = None,
) -> dict:
    raw = json.loads(input_json.read_text(encoding="utf-8"))
    sections = raw.get("data", []) if isinstance(raw, dict) else raw
    in_count = len(sections)

    existing_hashes, reference_shingles = collect_existing_corpus(
        textbook_dir=textbook_dir,
        generated_dir=generated_dir,
        extra_book_dirs=extra_book_dirs or [Path("data/raw_books")],
        # Never compare the book with itself or with its own output from an earlier run.
        exclude_files=(input_json, output_json),
    )

    seen_batch_hashes: set[str] = set()
    kept_shingles: list[set[tuple[str, ...]]] = list(reference_shingles)
    kept: list[dict] = []

    dropped_exact = 0
    dropped_near_dup = 0

    for sec in sections:
        paras = sec.get("paragraphs", []) if isinstance(sec, dict) else []
        context = paras[0].get("context", "") if paras and isinstance(paras[0], dict) else ""
        h = text_hash(context)

        if h in existing_hashes or h in seen_batch_hashes:
            dropped_exact += 1
            continue

        cur_shingles = word_shingles(context, n=5)
        is_near = any(jaccard_similarity(cur_shingles, ref) >= threshold for ref in kept_shingles)
        if is_near:
            dropped_near_dup += 1
            continue

        seen_batch_hashes.add(h)
        if cur_shingles:
            kept_shingles.append(cur_shingles)
        kept.append(sec)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps({"data": kept}, indent=2, ensure_ascii=False), encoding="utf-8")

    out_count = len(kept)
    append_csv_row(
        stats_csv,
        PIPELINE_STATS_FIELDS,
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "stage": "dedup",
            "book": book_name,
            "in_count": in_count,
            "out_count": out_count,
            "dropped_short": 0,
            "dropped_excluded_title": 0,
            "dropped_exact": dropped_exact,
            "dropped_near_dup": dropped_near_dup,
            "note": f"threshold={threshold};out={output_json}",
        },
    )

    print(
        f"Dedup stats: in={in_count}, out={out_count}, "
        f"dropped_exact={dropped_exact}, dropped_near_dup={dropped_near_dup}"
    )
    return {
        "in_count": in_count,
        "out_count": out_count,
        "dropped_exact": dropped_exact,
        "dropped_near_dup": dropped_near_dup,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Deduplicate parsed textbook sections.")
    parser.add_argument("--input-json", type=Path, default=Path("data/raw_openstax/biology_2e_parsed.json"))
    parser.add_argument("--output-json", type=Path, default=Path("data/raw_openstax/biology_2e_dedup.json"))
    parser.add_argument("--textbook-dir", type=Path, default=Path("example_textbook_data"))
    parser.add_argument("--generated-dir", type=Path, default=Path("generated_dataset"))
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--book", type=str, default="book")
    parser.add_argument("--stats-csv", type=Path, default=Path("results/pipeline_stats.csv"))
    args = parser.parse_args()

    deduplicate_sections(
        input_json=args.input_json,
        output_json=args.output_json,
        textbook_dir=args.textbook_dir,
        generated_dir=args.generated_dir,
        threshold=args.threshold,
        book_name=args.book,
        stats_csv=args.stats_csv,
    )


if __name__ == "__main__":
    main()
