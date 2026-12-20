"""Check that group dataset files follow the shared schema.

Run it before every pull request that adds data. Pass the files of several members
together to also find ids and uids that are used twice:

    python -m src.collect.check_schema data/group/C/dialogues.jsonl
    python -m src.collect.check_schema data/group/*/dialogues.jsonl --require-labels

One line is one dialogue (see ``data/group/example.jsonl`` and ``data/README.md``). ``labels`` may be
empty until the dialogue is annotated; ``--require-labels`` makes empty labels an error.
The exit code is 1 when a file has an error.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from datetime import date
from pathlib import Path

from src.collect.finalize_group import GROUP_NUMBER, MEMBERS

# Keys of one label object, in the order of Table 12 of the paper.
CRITERIA = ("answer_relevance", "informativeness", "groundedness", "coherence",
            "factual_consistency", "answerability", "specificity")
PAIRS_PER_DIALOGUE = 6  # as in the paper
TARGET_PAIRS = 250  # per member
ID_PATTERN = re.compile(rf"g{GROUP_NUMBER}_([{''.join(MEMBERS)}])_\d{{4}}")
STRING_FIELDS = ("id", "title", "context", "uid", "date")
OTHER_FIELDS = {"history": list, "qas": list, "source": dict, "generator": dict,
                "annotator": str, "labels": list, "llm_labels": list}
SOURCE_KEYS = ("title", "url", "license", "ai_clause")
GENERATOR_KEYS = ("model", "date")


def is_text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def is_date(value) -> bool:
    try:
        return date.fromisoformat(value).isoformat() == value
    except (TypeError, ValueError):
        return False


def check_labels(labels, n_pairs: int, name: str) -> list[str]:
    """Check one list of label objects (one object per QA pair)."""
    if not isinstance(labels, list) or len(labels) != n_pairs:
        return [f"{name}: expected a list with {n_pairs} objects, one per QA pair"]
    errors = []
    for number, label in enumerate(labels, start=1):
        where = f"{name}, pair {number}"
        if not isinstance(label, dict) or set(label) != set(CRITERIA):
            errors.append(f"{where}: expected exactly the keys {', '.join(CRITERIA)}")
            continue
        for key in CRITERIA:
            value = label[key]
            if key == "coherence" and number == 1:
                if value is not None:
                    errors.append(f"{where}: coherence of the first pair must be null")
            elif type(value) is not int or value not in (0, 1):
                errors.append(f"{where}: {key} must be 0 or 1, got {value!r}")
        if label["answerability"] == 0 and label["factual_consistency"] == 1:
            errors.append(f"{where}: factual_consistency must be 0 when answerability is 0")
    return errors


def check_qas(record: dict, n_expected: int) -> list[str]:
    errors, flat = [], []
    for number, qa in enumerate(record["qas"], start=1):
        question = qa.get("question") if isinstance(qa, dict) else None
        answer = qa.get("answer") if isinstance(qa, dict) else None
        text = answer.get("text") if isinstance(answer, dict) else None
        if not is_text(question) or not is_text(text):
            errors.append(f"qas, pair {number}: expected {{question, answer: {{text}}}} with non-empty text")
        elif "?" not in question:
            errors.append(f"qas, pair {number}: the question has no '?'")
        flat.extend((question, text))
    if len(record["qas"]) != n_expected:
        errors.append(f"qas: expected {n_expected} pairs, got {len(record['qas'])}")
    if record["history"] != flat:
        errors.append("history: must be [q1, a1, q2, a2, ...] with the same text as qas")
    return errors


def check_record(record, n_expected: int = PAIRS_PER_DIALOGUE, require_labels: bool = False) -> list[str]:
    """Return the list of schema errors of one dialogue (empty when it is valid)."""
    if not isinstance(record, dict):
        return ["expected a JSON object"]
    errors = [f"{key}: missing or empty" for key in STRING_FIELDS if not is_text(record.get(key))]
    errors += [f"{key}: missing or not a {kind.__name__}" for key, kind in OTHER_FIELDS.items()
               if not isinstance(record.get(key), kind)]
    if errors:
        return errors  # the checks below need these fields

    if not ID_PATTERN.fullmatch(record["id"]):
        errors.append(f"id: expected g{GROUP_NUMBER}_<{'|'.join(MEMBERS)}>_0001, got {record['id']!r}")
    if not is_date(record["date"]):
        errors.append(f"date: expected YYYY-MM-DD, got {record['date']!r}")
    errors += [f"source.{key}: missing or empty" for key in SOURCE_KEYS if not is_text(record["source"].get(key))]
    errors += [f"generator.{key}: missing or empty" for key in GENERATOR_KEYS
               if not is_text(record["generator"].get(key))]
    if record.get("synthetic") is not True:
        errors.append("synthetic: must be true (the dialogues are generated by an LLM)")
    errors += check_qas(record, n_expected)

    n_pairs = len(record["qas"])
    if record["labels"]:
        errors += check_labels(record["labels"], n_pairs, "labels")
        if not is_text(record["annotator"]):
            errors.append("annotator: must be set when labels are filled in")
    elif require_labels:
        errors.append("labels: empty")
    for number, entry in enumerate(record["llm_labels"], start=1):
        name = f"llm_labels[{number}]"
        if not isinstance(entry, dict) or not is_text(entry.get("model")) or not is_date(entry.get("date")):
            errors.append(f"{name}: expected {{model, date, labels}}")
        else:
            errors += check_labels(entry.get("labels"), n_pairs, f"{name}.labels")
    return errors


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+", help="JSONL files (patterns such as data/group/*/dialogues.jsonl work)")
    parser.add_argument("--require-labels", action="store_true", help="empty labels are an error")
    parser.add_argument("--pairs", type=int, default=PAIRS_PER_DIALOGUE, help="QA pairs per dialogue (default 6)")
    args = parser.parse_args(argv)

    # PowerShell and cmd do not expand patterns, so they are expanded here.
    paths = list(dict.fromkeys(Path(match) for item in args.files for match in sorted(glob.glob(item)) or [item]))
    seen: dict[tuple[str, str], str] = {}
    n_errors = 0
    for path in paths:
        if not path.is_file():
            print(f"{path}: file not found")
            n_errors += 1
            continue
        n_dialogues = n_pairs = n_labelled = file_errors = 0
        members = set()
        with path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                where = f"{path}, line {line_number}"
                n_dialogues += 1
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    errors = [f"invalid JSON ({error.msg})"]
                else:
                    errors = check_record(record, args.pairs, args.require_labels)
                    if isinstance(record, dict):
                        for key in ("id", "uid"):
                            value = record.get(key)
                            if is_text(value):
                                first = seen.setdefault((key, value), where)
                                if first != where:
                                    errors.append(f"{key}: {value} is already used in {first}")
                        match = ID_PATTERN.fullmatch(record["id"]) if is_text(record.get("id")) else None
                        members.update(match.groups() if match else ())
                        if isinstance(record.get("qas"), list):
                            n_pairs += len(record["qas"])
                            n_labelled += len(record["qas"]) if record.get("labels") else 0
                for error in errors:
                    print(f"{where}: {error}")
                file_errors += len(errors)
        if not n_dialogues:
            print(f"{path}: no dialogues found")
            file_errors += 1
        folder = path.resolve().parent.name
        if len(members) > 1 or (folder in MEMBERS and members - {folder}):
            print(f"{path}: ids belong to member {', '.join(sorted(members))}")
            file_errors += 1
        print(f"{path}: {n_dialogues} dialogues, {n_pairs} QA pairs ({n_labelled} labelled, "
              f"target {TARGET_PAIRS} per member), {file_errors} errors")
        n_errors += file_errors
    return 1 if n_errors else 0


if __name__ == "__main__":
    sys.exit(main())
