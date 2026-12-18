"""Add the group dataset fields to dialogues written by ``generate_dialogs``.

The group dataset (project-rules.md section 2) keeps the released fields
``title, history, qas, uid`` plus ``context`` and adds traceability fields:
``id`` (``g03_<member>_0001``), ``source``, ``generator``, ``annotator``,
``labels``, ``llm_labels`` and ``date``. Labels stay empty here; they are
filled by the annotation step.

Example (run from the repository root):
    python -m src.collect.finalize_group --input data/group/raw/C_book_high.jsonl \
        --output data/group/C/dialogues.jsonl --member C --source-title "<book title>" \
        --source-url "<book url>" --license "CC BY-NC 4.0" --ai-clause "<what the book says about AI use>"
An existing output file is never overwritten. Add the next batch with ``--append --start <next number>``,
then check the result with ``python -m src.collect.check_schema``.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

GROUP_NUMBER = "03"
MEMBERS = ("A", "B", "C", "D")
# Generator fields that are kept for analysis; "errors" is dropped (always empty here).
KEPT_GENERATOR_FIELDS = ("section_index", "info_level", "synthetic", "rejected_student_turns")


def make_id(member: str, number: int) -> str:
    return f"g{GROUP_NUMBER}_{member}_{number:04d}"


def finalize(rows: list[dict], member: str, source: dict, start: int, today: str) -> list[dict]:
    """Return the rows in group format, numbered from ``start`` in input order."""
    out, seen_uids = [], set()
    for offset, row in enumerate(rows):
        where = f"input line {offset + 1}"
        for key in ("title", "context", "history", "qas", "uid", "generator"):
            if key not in row:
                raise ValueError(f"{where}: missing field {key!r}")
        if row.get("errors"):
            raise ValueError(f"{where}: dialogue has generation errors; use only the main output file")
        if not row["qas"] or len(row["history"]) != 2 * len(row["qas"]):
            raise ValueError(f"{where}: history and qas do not match")
        if row["uid"] in seen_uids:
            raise ValueError(f"{where}: duplicate uid {row['uid']}")
        seen_uids.add(row["uid"])

        record = {
            "id": make_id(member, start + offset),
            "title": row["title"],
            "context": row["context"],
            "history": row["history"],
            "qas": row["qas"],
            "uid": row["uid"],
            "source": source,
            "generator": row["generator"],
            "annotator": "",
            "labels": [],
            "llm_labels": [],
            "date": today,
        }
        record.update({k: row[k] for k in KEPT_GENERATOR_FIELDS if k in row})
        out.append(record)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--input", type=Path, required=True, help="generate_dialogs output JSONL")
    p.add_argument("--output", type=Path, required=True, help="group-format JSONL")
    p.add_argument("--member", choices=MEMBERS, required=True, help="member code used in ids")
    p.add_argument("--start", type=int, default=1, help="first id number (default 1)")
    p.add_argument("--source-title", required=True, help="book title")
    p.add_argument("--source-url", required=True, help="book home page")
    p.add_argument("--license", required=True, help='license as written in the book, e.g. "CC BY-NC 4.0"')
    p.add_argument("--ai-clause", required=True,
                   help='what the book says about AI use, e.g. "No AI restriction found (preface, license page)"')
    p.add_argument("--append", action="store_true",
                   help="add a new batch to an existing output file (set --start to the next id number)")
    args = p.parse_args(argv)
    if args.output.exists() and not args.append:
        p.error(f"{args.output} already exists and may contain labels; use --append or another file")

    with args.input.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    source = {"title": args.source_title, "url": args.source_url, "license": args.license,
              "ai_clause": args.ai_clause}
    records = finalize(rows, args.member, source, args.start, date.today().isoformat())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a" if args.append else "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    pairs = sum(len(r["qas"]) for r in records)
    print(f"{len(records)} dialogues, {pairs} QA pairs, ids "
          f"{records[0]['id'] if records else '-'}..{records[-1]['id'] if records else '-'} -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
