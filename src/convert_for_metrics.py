"""Convert Book2Dial JSONL data to the legacy metrics input format.

Owner: Long (work item D).

The scripts in ``metrics/`` expect one JSON object per dialogue with a
``context`` string and a flat, alternating ``dialogue`` list. This converter
accepts released/group dialogue records (``qas`` or ``history``) and the
turn-level records produced by ``src.split``.
"""
from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any


def _answer_text(value: Any, location: str) -> str:
    if isinstance(value, dict):
        value = value.get("text")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location}: answer must be a non-empty string")
    return value.strip()


def _qas_to_dialogue(qas: list, location: str) -> list[str]:
    if not qas:
        raise ValueError(f"{location}: qas must not be empty")
    dialogue = []
    for index, qa in enumerate(qas, start=1):
        if not isinstance(qa, dict):
            raise ValueError(f"{location}: qas[{index - 1}] must be an object")
        question = qa.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"{location}: qas[{index - 1}] has no question")
        dialogue.extend((question.strip(), _answer_text(qa.get("answer"), location)))
    return dialogue


def _history_to_dialogue(history: Any, location: str) -> list[str]:
    if isinstance(history, list) and all(isinstance(item, str) for item in history):
        dialogue = [item.strip() for item in history]
    elif isinstance(history, list) and all(isinstance(item, dict) for item in history):
        dialogue = []
        for index, pair in enumerate(history, start=1):
            question = pair.get("question")
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"{location}: history[{index - 1}] has no question")
            dialogue.extend((question.strip(), _answer_text(pair.get("answer"), location)))
    else:
        raise ValueError(f"{location}: history must be a flat string list or a QA-pair list")
    if not dialogue or len(dialogue) % 2:
        raise ValueError(f"{location}: dialogue must contain complete question-answer pairs")
    if any(not text for text in dialogue):
        raise ValueError(f"{location}: dialogue contains an empty turn")
    return dialogue


def attach_textbook_context(rows: list[dict], textbook_json: Path) -> list[dict]:
    """Fill missing contexts from aligned textbook sections and verify titles."""
    try:
        sections = json.loads(textbook_json.read_text(encoding="utf-8"))["data"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError(f"{textbook_json}: expected a JSON object with a 'data' list") from error
    if not isinstance(sections, list):
        raise ValueError(f"{textbook_json}: 'data' must be a list")
    if len(rows) != len(sections):
        raise ValueError(
            f"Dialogue and textbook counts differ: {len(rows)} != {len(sections)}"
        )

    enriched = []
    for position, (row, section) in enumerate(zip(rows, sections), start=1):
        location = f"{textbook_json}, record {position}"
        if not isinstance(row, dict) or not isinstance(section, dict):
            raise ValueError(f"{location}: dialogue and textbook entries must be objects")
        if row.get("title") != section.get("title"):
            raise ValueError(
                f"{location}: title mismatch: {row.get('title')!r} != {section.get('title')!r}"
            )
        paragraphs = section.get("paragraphs") or []
        context = paragraphs[0].get("context") if paragraphs and isinstance(paragraphs[0], dict) else None
        if not isinstance(context, str) or not context.strip():
            raise ValueError(f"{location}: first paragraph has no context")
        updated = dict(row)
        if not isinstance(updated.get("context"), str) or not updated["context"].strip():
            updated["context"] = context
        enriched.append(updated)
    return enriched


def convert_records(rows: list[dict], source: str = "input") -> list[dict[str, Any]]:
    """Convert rows in source order, combining turn-level split rows by uid."""
    dialogues: OrderedDict[str, dict[str, Any]] = OrderedDict()
    for line_number, row in enumerate(rows, start=1):
        location = f"{source}, line {line_number}"
        if not isinstance(row, dict):
            raise ValueError(f"{location}: expected a JSON object")
        context = row.get("context")
        if not isinstance(context, str) or not context.strip():
            raise ValueError(f"{location}: context must be a non-empty string")

        # Released and newly generated dialogue-level schema.
        if isinstance(row.get("qas"), list):
            dialogue = _qas_to_dialogue(row["qas"], location)
            uid = str(row.get("uid") or row.get("id") or f"line-{line_number}")
            if uid in dialogues:
                raise ValueError(f"{location}: duplicate dialogue id {uid}")
            dialogues[uid] = {"context": context.strip(), "dialogue": dialogue}
            continue
        if isinstance(row.get("history"), list) and "question" not in row:
            dialogue = _history_to_dialogue(row["history"], location)
            uid = str(row.get("uid") or row.get("id") or f"line-{line_number}")
            if uid in dialogues:
                raise ValueError(f"{location}: duplicate dialogue id {uid}")
            dialogues[uid] = {"context": context.strip(), "dialogue": dialogue}
            continue

        # Turn-level schema emitted by src.split: one QA row per line.
        uid = row.get("uid")
        question, answer = row.get("question"), row.get("reference")
        if not isinstance(uid, str) or not uid.strip():
            raise ValueError(f"{location}: expected qas/history or a turn record with uid")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"{location}: question must be a non-empty string")
        answer = _answer_text(answer, location)
        if uid not in dialogues:
            dialogues[uid] = {"context": context.strip(), "dialogue": [], "_ids": set()}
        record = dialogues[uid]
        if record["context"] != context.strip():
            raise ValueError(f"{location}: context differs within dialogue {uid}")
        sample_id = row.get("id")
        if sample_id in record["_ids"]:
            raise ValueError(f"{location}: duplicate sample id {sample_id}")
        record["_ids"].add(sample_id)
        record["dialogue"].extend((question.strip(), answer))

    output = []
    for uid, record in dialogues.items():
        dialogue = record["dialogue"]
        if not dialogue or len(dialogue) % 2:
            raise ValueError(f"{source}: dialogue {uid} has incomplete QA pairs")
        output.append({"context": record["context"], "dialogue": dialogue})
    if not output:
        raise ValueError(f"{source}: no dialogue records found")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True, help="Input JSONL file")
    parser.add_argument("--output", type=Path, required=True, help="Output metrics JSONL file")
    parser.add_argument(
        "--textbook-json", type=Path,
        help="Textbook JSON aligned one-to-one and in the same order as dialogue rows",
    )
    args = parser.parse_args()

    rows = []
    with args.input.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"{args.input}, line {line_number}: invalid JSON") from error

    if args.textbook_json:
        rows = attach_textbook_context(rows, args.textbook_json)
    converted = convert_records(rows, str(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        for record in converted:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Converted {len(rows)} records into {len(converted)} dialogues: {args.output}")


if __name__ == "__main__":
    main()
