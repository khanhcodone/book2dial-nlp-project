"""Scoring sheets for people, and the final labels (docs/annotation_guideline.md, section 5).

A sheet is three files. ``<name>.html`` is a scoring page: open it in a browser (it works offline),
score with the keys 1 and 0, and download the filled CSV at the end. To work without the page, read
``<name>.md`` and type 0 or 1 in every empty cell of ``<name>.csv``; cells with ``-`` stay as they are.

    # Whole dialogues, for a pilot round or the cross-check of another member's data
    python -m src.annotate.review sheet --input data/group/C/dialogues.jsonl --sample 5 --output <name>
    python -m src.annotate.review labels --sheet <name>.csv --annotator C --output <file>.jsonl

    # After two LLMs scored the data: a person decides where they differ and checks 20% of the rest
    python -m src.annotate.review review --input data/group/C/dialogues.jsonl \
        --llm llm_labels_1.jsonl llm_labels_2.jsonl --output <name>
    python -m src.annotate.review merge --input data/group/C/dialogues.jsonl \
        --llm llm_labels_1.jsonl llm_labels_2.jsonl --sheet <name>.csv --member C

``labels`` writes the format of ``src.annotate.kappa``. ``review`` never shows the LLM labels, so
they cannot influence the person. ``--human`` takes labels that people already agreed on for whole
dialogues (same format); they are used as they are. ``page`` makes the scoring page of an existing CSV.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
import re
import sys
from datetime import date
from pathlib import Path

from src.annotate import kappa
from src.annotate.llm_judge import read_jsonl, write_jsonl
from src.collect.check_schema import CRITERIA, check_labels
from src.collect.finalize_group import MEMBERS

SKIP = "-"  # cell that does not need a score
MAX_CHECK_ERROR = 0.15  # above this share of wrong LLM labels, a person scores the whole criterion
LINKED = {"answerability", "factual_consistency"}  # answerability 0 forces factual consistency 0
HEADER = ["id", "pair", "question", *CRITERIA, "note"]
PAGE = Path(__file__).with_name("score_page.html")
PAGE_ORDER = ("answer_relevance", "informativeness", "groundedness", "coherence",
              "answerability", "factual_consistency", "specificity")  # answerability 0 answers the next one
GUIDELINE = Path(__file__).resolve().parents[2] / "docs" / "annotation_guideline.md"
NOT_EXPLAINED = re.compile(r"\W*this is not explained here\W*", re.IGNORECASE)  # the teacher's fixed sentence


def all_criteria(number: int) -> set[str]:
    """Criteria to score for a pair; coherence is not scored for the first pair."""
    return set(CRITERIA) - ({"coherence"} if number == 1 else set())


# ------------------------------------------------------------------ sheets
def guideline_rules() -> dict:
    """Read the rules that the page shows, so that they are always those of the guideline."""
    def plain(text: str) -> str:
        return re.sub(r"[`*]", "", text).strip()

    def table(section: str) -> list[list[str]]:
        lines = [line for line in section.splitlines() if line.startswith("|")]
        return [[plain(cell) for cell in line.strip("| ").split("|")] for line in lines[2:]]

    text = GUIDELINE.read_text(encoding="utf-8")
    parts = re.search(r"\n(Three rules to remember:\n.*?\n\n).*?### What each criterion means\n(.*?\n\n)"
                      r"(Informativeness of the.*?)\nWhere this comes from.*?(### When you are not sure.*?)\n## 3\..*?"
                      r"\n## 4\. Hard cases\n(.*?)\n## 5\.", text, re.DOTALL)
    rules = {row[0].lower().replace(" ", "_"): row for row in table(parts[2] if parts else "")}
    if set(rules) != set(CRITERIA):
        raise SystemExit(f"{GUIDELINE}: the rules in sections 2 and 4 were not found")
    more = re.sub(r"\n +(?=[^ -])", " ", parts[1] + parts[3] + "\n" + parts[4])  # join wrapped lines
    more = re.sub(r"(?<=[^\n])\n(?=when it contains none)", " ", more)
    return {"criteria": [dict(zip(("label", "meaning", "one", "zero"), rules[name]), name=name) for name in PAGE_ORDER],
            "more_rules": plain(more.replace("### ", "")), "hard_cases": table(parts[5])}


def write_page(path: Path, records: list[dict], rows: list[dict]) -> None:
    """Write the scoring page for the rows of a sheet. The scores in the rows are the starting point."""
    ids = {row["id"] for row in rows}
    cells = [{"id": row["id"], "pair": int(row["pair"]), "note": row["note"] or "",
              "cells": {name: (row[name] or "").strip() for name in CRITERIA}} for row in rows]
    asked = json.dumps([[c["id"], c["pair"], [name for name in CRITERIA if c["cells"][name] != SKIP]] for c in cells])
    data = {"name": path.stem, "header": HEADER, "rows": cells, **guideline_rules(),
            # The browser saves the scores under this key: same sheet, same scores.
            "key": f"{path.stem}-{hashlib.sha256(asked.encode()).hexdigest()[:12]}",
            "dialogues": [{"id": record["id"], "context": record["context"], "turns": [
                {"question": qa["question"], "answer": qa["answer"]["text"],
                 "unanswered": bool(NOT_EXPLAINED.fullmatch(qa["answer"]["text"]))} for qa in record["qas"]]}
                for record in records if record["id"] in ids]}
    text = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")  # nothing can end the script element
    path.write_text(PAGE.read_text(encoding="utf-8").replace("{{DATA}}", text), encoding="utf-8")


def write_sheet(prefix: Path, records: list[dict], needed: dict) -> None:
    """Write the three files. ``needed`` maps (id, pair number) to the criteria to score."""
    md_path, csv_path = prefix.with_name(prefix.name + ".md"), prefix.with_name(prefix.name + ".csv")
    if csv_path.exists():
        raise SystemExit(f"{csv_path} already exists and may contain scores; choose another name")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    text = ["# Scoring sheet", "",
            f"Fill in the empty cells of `{csv_path.name}` with 0 or 1, following `docs/annotation_guideline.md`.",
            "Score alone. Use only the context and the earlier turns of the same dialogue.", ""]
    rows = []
    for record in records:
        numbers = [n for n in range(1, len(record["qas"]) + 1) if needed.get((record["id"], n))]
        if not numbers:
            continue
        text += ["---", f"## {record['id']}", "", "### Context", "", record["context"], "", "### Dialogue", ""]
        for number, qa in enumerate(record["qas"], start=1):
            wanted = needed.get((record["id"], number), set())
            names = "all" if wanted == all_criteria(number) else ", ".join(c for c in CRITERIA if c in wanted)
            text += [f"**Pair {number}** (score: {names or 'nothing'})", f"- Student: {qa['question']}",
                     f"- Teacher: {qa['answer']['text']}", ""]
            if wanted:
                rows.append([record["id"], number, qa["question"],
                             *("" if c in wanted else SKIP for c in CRITERIA), ""])
    md_path.write_text("\n".join(text), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as file:  # the BOM is for Excel
        csv.writer(file).writerows([HEADER, *rows])
    write_page(csv_path.with_suffix(".html"), records, [dict(zip(HEADER, row)) for row in rows])
    cells = sum(row.count("") - 1 for row in rows)  # the empty note is not a score
    print(f"{len(rows)} pairs, {cells} scores to fill in -> {csv_path.with_suffix('.html')} (or .md and .csv)")


def read_rows(path: Path) -> list[dict]:
    # Some spreadsheet programs save CSV files in another encoding. Only ids and scores are read, and they are ASCII.
    text = path.read_bytes().decode("utf-8-sig", errors="replace")
    # Excel writes ";" or tabs instead of "," with some regional settings.
    delimiter = max(",;\t", key=text.splitlines()[0].count)
    return list(csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter))


def read_sheet(path: Path) -> dict:
    """Return {(id, pair number): {criterion: 0/1}} for the scored cells; stop on invalid cells."""
    scores, errors = {}, []
    for row in read_rows(path):
        key = (row["id"], int(row["pair"]))
        if key in scores:
            errors.append(f"{key[0]} pair {key[1]}: listed twice")
        scores[key] = {}
        for name in CRITERIA:
            value = (row[name] or "").strip()
            if value in ("0", "1"):
                scores[key][name] = int(value)
            elif value != SKIP:
                errors.append(f"{key[0]} pair {key[1]}: {name} is {value or 'empty'}, expected 0 or 1")
        if scores[key].get("answerability") == 0 and scores[key].get("factual_consistency") == 1:
            errors.append(f"{key[0]} pair {key[1]}: answerability is 0, so factual_consistency must be 0")
    if errors:
        more = [f"... and {len(errors) - 15} more"] if len(errors) > 15 else []
        raise SystemExit("\n".join([f"{path}: {len(errors)} cells to correct", *errors[:15], *more]))
    return scores


def make_sheet(args) -> None:
    records = read_jsonl(args.input)
    known = {record["id"] for record in records}
    unknown = (set(args.ids or []) | set(args.exclude_ids)) - known
    if unknown:
        raise SystemExit(f"unknown ids: {', '.join(sorted(unknown))}")
    chosen = set(args.ids) if args.ids else set(
        random.Random(args.seed).sample(sorted(known - set(args.exclude_ids)), args.sample))
    records = [record for record in records if record["id"] in chosen]
    write_sheet(args.output, records, {(record["id"], number): all_criteria(number) for record in records
                                       for number in range(1, len(record["qas"]) + 1)})


def make_page(args) -> None:
    path = args.sheet.with_suffix(".html")
    write_page(path, read_jsonl(args.input), read_rows(args.sheet))
    print(f"scoring page -> {path}")


def sheet_to_labels(args) -> None:
    dialogues: dict[str, dict] = {}
    for (dialogue, number), scores in read_sheet(args.sheet).items():
        if set(scores) != all_criteria(number):
            raise SystemExit(f"{dialogue} pair {number}: this command needs sheets with all criteria")
        dialogues.setdefault(dialogue, {})[number] = {c: scores.get(c) for c in CRITERIA}
    rows = []
    for dialogue, pairs in dialogues.items():
        if sorted(pairs) != list(range(1, len(pairs) + 1)):
            raise SystemExit(f"{dialogue}: pairs are missing")
        rows.append({"id": dialogue, "annotator": args.annotator, "date": date.today().isoformat(),
                     "labels": [pairs[number] for number in sorted(pairs)]})
    write_jsonl(args.output, rows)
    print(f"{len(rows)} dialogues -> {args.output}")


# ------------------------------------------------------- two LLMs and a person
def load_llm(paths: list[Path], records: list[dict]) -> list[tuple[str, dict]]:
    """Load the two LLM files and check that they cover every pair of the data."""
    expected = {(record["id"], number) for record in records for number in range(1, len(record["qas"]) + 1)}
    loaded = [kappa.load(path) for path in paths]
    if loaded[0][0] == loaded[1][0]:
        raise SystemExit(f"both files are from {loaded[0][0]}")
    for path, (_, pairs) in zip(paths, loaded):
        if set(pairs) != expected:
            raise SystemExit(f"{path}: {len(expected - set(pairs))} pairs missing, "
                             f"{len(set(pairs) - expected)} unknown pairs")
    return loaded


def load_human(path: Path | None, records: list[dict]) -> dict:
    """Return {(id, pair number): labels} for the dialogues that people already agreed on."""
    if path is None:
        return {}
    pairs = kappa.load(path)[1]
    sizes = {record["id"]: len(record["qas"]) for record in records}
    if set(pairs) != {(key[0], n) for key in pairs for n in range(1, sizes.get(key[0], 0) + 1)}:
        raise SystemExit(f"{path}: expected whole dialogues of the input file")
    return pairs


def plan_review(llm, human: dict, share: float, seed: int) -> tuple[dict, set]:
    """Return the criteria that a person scores for each pair, and the pairs of the check sample."""
    (_, first), (_, second) = llm
    needed, agreed = {}, []
    for key in sorted(set(first) - set(human)):
        differ = {c for c in CRITERIA if first[key][c] != second[key][c]}
        if differ & LINKED:
            differ |= LINKED
        if differ:
            needed[key] = differ
        else:
            agreed.append(key)
    checked = set(random.Random(seed).sample(agreed, math.ceil(share * len(agreed))))
    needed.update({key: all_criteria(key[1]) for key in checked})
    return needed, checked


def make_review(args) -> None:
    records = read_jsonl(args.input)
    llm, human = load_llm(args.llm, records), load_human(args.human, records)
    needed, checked = plan_review(llm, human, args.check_share, args.seed)
    n_pairs = len(llm[0][1]) - len(human)
    print(f"{n_pairs} pairs: the LLMs differ on {len(needed) - len(checked)}, "
          f"{len(checked)} of the other {n_pairs - len(needed) + len(checked)} are checked")
    write_sheet(args.output, records, needed)


def merge(args) -> None:
    records = read_jsonl(args.input)
    if any(record["labels"] for record in records) and not args.force:
        raise SystemExit(f"{args.input} already has labels; use --force to replace them")
    llm, human = load_llm(args.llm, records), load_human(args.human, records)
    needed, checked = plan_review(llm, human, args.check_share, args.seed)
    scores = read_sheet(args.sheet)
    if {key: set(value) for key, value in scores.items()} != needed:
        raise SystemExit(f"{args.sheet} does not belong to these files (or --check-share / --seed changed)")

    first, second = llm[0][1], llm[1][1]
    entries = [{row["id"]: row for row in read_jsonl(path)} for path in args.llm]
    for record in records:
        labels = []
        for number in range(1, len(record["qas"]) + 1):
            key = (record["id"], number)
            labels.append(human[key] if key in human else {**first[key], **scores.get(key, {})})
        errors = check_labels(labels, len(record["qas"]), record["id"])
        if errors:
            raise SystemExit("\n".join(errors))
        record["labels"], record["annotator"] = labels, args.member
        record["llm_labels"] = [{"model": rows[record["id"]]["annotator"], "date": rows[record["id"]]["date"],
                                 "provider": rows[record["id"]].get("provider", ""),
                                 "prompt_version": rows[record["id"]].get("prompt_version", ""),
                                 "labels": rows[record["id"]]["labels"]} for rows in entries]
    write_jsonl(args.input, records)

    def without_human(pairs):
        return {key: value for key, value in pairs.items() if key not in human}

    # The pairs scored by people only are not part of the comparison of the two LLMs.
    agreement = {row["criterion"]: row for row in kappa.compare(
        (llm[0][0], without_human(first)), (llm[1][0], without_human(second)))[0]}
    report = []
    for name in CRITERIA:
        values = [(first[key][name], scores[key][name]) for key in checked if name in scores[key]]
        wrong = sum(a != b for a, b in values)
        report.append({"criterion": name, "pairs": agreement[name]["n"], "llm_agreement": agreement[name]["agreement"],
                       "llm_kappa": agreement[name]["kappa"],
                       "decided_by_person": sum(first[key][name] != second[key][name] for key in needed),
                       "checked": len(values), "wrong_in_check": wrong,
                       "score_all_again": "yes" if values and wrong / len(values) > MAX_CHECK_ERROR else "no"})
    print(f"{'criterion':<21}{'pairs':>6}{'agree':>7}{'kappa':>7}{'decided':>9}{'checked':>9}{'wrong':>7}")
    for row in report:
        print(f"{row['criterion']:<21}{row['pairs']:>6}{row['llm_agreement']:>7}{row['llm_kappa']:>7}"
              f"{row['decided_by_person']:>9}{row['checked']:>9}{row['wrong_in_check']:>7}"
              + ("  <- above 15%: a person should score this criterion for all pairs"
                 if row["score_all_again"] == "yes" else ""))
    if human:
        for name, pairs in llm:
            rows = kappa.compare(("people", human), (name, {key: pairs[key] for key in human}))[0]
            print(f"people / {name}, {len(human)} pairs: " + ", ".join(
                f"{row['criterion']} {row['agreement']} (kappa {row['kappa']})" for row in rows))
    if args.report:
        kappa.write_csv(args.report, report, list(report[0]))
    print(f"labels of {len(records)} dialogues -> {args.input}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("sheet", help="sheet with all criteria for whole dialogues")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="name of the sheet, without extension")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--ids", nargs="+", help="dialogue ids")
    group.add_argument("--sample", type=int, help="number of random dialogues")
    p.add_argument("--exclude-ids", nargs="+", default=[], help="ids that --sample must not pick")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(run=make_sheet)

    p = commands.add_parser("page", help="scoring page for an existing CSV")
    p.add_argument("--input", type=Path, required=True, help="dialogues.jsonl")
    p.add_argument("--sheet", type=Path, required=True, help="CSV of the sheet or review command")
    p.set_defaults(run=make_page)

    p = commands.add_parser("labels", help="turn a filled sheet into a labels file")
    p.add_argument("--sheet", type=Path, required=True)
    p.add_argument("--annotator", required=True, help="name or member code of the scorer")
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(run=sheet_to_labels)

    for command, run, text in (("review", make_review, "sheet with the pairs that a person must score"),
                               ("merge", merge, "write the final labels into the dialogues file")):
        p = commands.add_parser(command, help=text)
        p.add_argument("--input", type=Path, required=True, help="dialogues.jsonl")
        p.add_argument("--llm", type=Path, nargs=2, required=True, help="labels files of the two LLMs")
        p.add_argument("--human", type=Path, help="labels that people agreed on, for whole dialogues")
        p.add_argument("--check-share", type=float, default=0.2, help="share of the agreed pairs to check")
        p.add_argument("--seed", type=int, default=42)
        if command == "review":
            p.add_argument("--output", type=Path, required=True, help="name of the sheet, without extension")
        else:
            p.add_argument("--sheet", type=Path, required=True, help="filled CSV of the review command")
            p.add_argument("--member", choices=MEMBERS, required=True, help="who decided the labels")
            p.add_argument("--report", type=Path, help="CSV with the agreement and the check result")
            p.add_argument("--force", action="store_true", help="replace existing labels")
        p.set_defaults(run=run)

    args = parser.parse_args(argv)
    args.run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
