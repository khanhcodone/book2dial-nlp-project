"""Label dialogues with an LLM: seven 0/1 criteria per QA pair (docs/annotation_guideline.md).

Run it once per model. The two models must be from different families, and neither from the
family of the model that generated the dialogues. The output has the format of
``src.annotate.kappa``, so the two files can be compared directly:

    python -m src.annotate.llm_judge --input data/group/C/dialogues.jsonl \
        --output data/group/raw/llm_labels_1.jsonl --model <model id> --provider <provider slug>

Each dialogue takes two calls. ``coherence.txt`` shows only the previous answers and the next
questions. In llm_judge_v1 the models could also read the textbook for this criterion, and they
often took the "previous point" from the book, so they called most questions a follow-up.
``content.txt`` gives the other six criteria. It is the prompt of v1 without changes, because the
reworded one in v2 was not better for any model. Its own coherence label is not used.

This costs money. Check the size of the run first with ``--dry-run`` (no API call), then try
``--limit 2``. Finished calls are cached, so a second run only repeats the calls that failed.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Callable

from src.collect.check_schema import CRITERIA

PROMPT_VERSION = "llm_judge_v3"
PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts"
CONTENT_CRITERIA = [name for name in CRITERIA if name != "coherence"]
MAX_FORMAT_RETRIES = 2  # extra calls when the output is not valid
MAX_TOKENS = 4000
RETRY_NOTE = ("\n\nNote (retry {attempt}): your previous output was not valid ({problem}). "
              "Return only the JSON object described above.")
REASONING = {"off": False, "on": True, "default": None}


def fill(template: str, **fields: str) -> str:
    """Fill the fields in one pass, so braces in the textbook or in the dialogue are never read as fields."""
    return re.sub(r"\{(\w+)\}", lambda match: fields.get(match.group(1), match.group(0)), template)


def build_prompts(templates: dict[str, str], record: dict) -> dict[str, str]:
    """Return the prompts of one dialogue. A dialogue with one pair has no coherence prompt."""
    turns = [(qa["question"], qa["answer"]["text"]) for qa in record["qas"]]
    last = str(len(turns))
    dialogue = "\n\n".join(f"Pair {number}\nStudent: {question}\nTeacher: {answer}"
                           for number, (question, answer) in enumerate(turns, start=1))
    prompts = {"content": fill(templates["content"], context=record["context"], dialogue=dialogue, last_pair=last)}
    if len(turns) > 1:
        transitions = "\n\n".join(
            f"Pair {number}\nPrevious answer: {turns[number - 2][1]}\nQuestion: {turns[number - 1][0]}"
            for number in range(2, len(turns) + 1))
        prompts["coherence"] = fill(templates["coherence"], transitions=transitions, last_pair=last)
    return prompts


def parse_scores(text: str, numbers: list[int], criteria: list[str]) -> list[dict]:
    """Return one {criterion: 0/1} per pair; raise ValueError when the output cannot be used."""
    try:
        pairs = json.loads(text[text.find("{"):text.rfind("}") + 1])["pairs"]
        found = [int(pair["pair"]) for pair in pairs]
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError("not a JSON object with a list of pairs") from error
    if found != numbers:
        raise ValueError(f"expected pairs {numbers[0]} to {numbers[-1]}, got {found}")
    scores = []
    for number, pair in zip(numbers, pairs):
        values = {}
        for name in criteria:
            value = pair.get(name)
            if isinstance(value, bool) or value in ("0", "1"):
                value = int(value)
            if type(value) is not int or value not in (0, 1):
                raise ValueError(f"pair {number}: {name} is {value!r}, expected 0 or 1")
            values[name] = value
        scores.append(values)
    return scores


def ask(client, prompt: str, parse: Callable, max_tokens: int = MAX_TOKENS) -> tuple:
    """Return (parsed output, error, retries) for one prompt.

    ``parse`` turns the output into the result and raises ValueError when it cannot be used.
    Only new calls count as tries. Invalid replies of an earlier run come from the cache, so
    running the script again gives a failed prompt new tries.
    """
    attempt, new_calls, problem = 0, 0, None
    while new_calls <= MAX_FORMAT_RETRIES:
        # The note changes the prompt, so a retry is not answered with the same cached reply.
        note = RETRY_NOTE.format(attempt=attempt, problem=problem) if attempt else ""
        result = client.chat(prompt + note, max_tokens=max_tokens)
        attempt += 1
        new_calls += not result.cached
        if result.error:
            return None, result.error, attempt - 1
        try:
            if result.invalid:
                raise ValueError("empty or cut off")
            return parse(result.text), None, attempt - 1
        except ValueError as error:
            problem = str(error)
    return None, f"invalid output: {problem}", attempt - 1


def judge(client, templates: dict[str, str], record: dict) -> dict:
    """Score one dialogue. The result has ``error`` instead of ``labels`` when a call fails."""
    prompts = build_prompts(templates, record)
    numbers = list(range(1, len(record["qas"]) + 1))
    content, error, retries = ask(client, prompts["content"],
                                  lambda text: parse_scores(text, numbers, CONTENT_CRITERIA))
    coherence = []
    if not error and "coherence" in prompts:
        coherence, error, more = ask(client, prompts["coherence"],
                                     lambda text: parse_scores(text, numbers[1:], ["coherence"]))
        retries += more
    if error:
        return {"id": record["id"], "error": error, "retries": retries}
    labels, changed = [], 0
    for scores, link in zip(content, [{"coherence": None}, *coherence]):
        merged = {**scores, **link}
        if merged["answerability"] == 0 and merged["factual_consistency"] == 1:  # fixed rule of the guideline
            merged["factual_consistency"] = 0
            changed += 1
        labels.append({name: merged[name] for name in CRITERIA})
    return {"id": record["id"], "labels": labels, "rule_fixes": changed, "retries": retries}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write through a temporary file, so an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True, help="dialogues JSONL with id, context and qas")
    parser.add_argument("--output", type=Path, required=True, help="labels JSONL")
    parser.add_argument("--model", required=True, help="model id")
    parser.add_argument("--provider", help="OpenRouter provider slug, so that every call uses the same host")
    parser.add_argument("--reasoning", choices=REASONING, default="off", help="thinking mode (default off)")
    parser.add_argument("--limit", type=int, help="score only the first N dialogues")
    parser.add_argument("--workers", type=int, default=4, help="parallel calls (default 4)")
    parser.add_argument("--cache-dir", default="cache/llm")
    parser.add_argument("--log", default="results/llm_calls.csv", help="per-call CSV log")
    parser.add_argument("--dry-run", action="store_true", help="show the first prompt and the size of the run, then stop")
    args = parser.parse_args(argv)

    templates = {name: (PROMPT_DIR / PROMPT_VERSION / f"{name}.txt").read_text(encoding="utf-8")
                 for name in ("content", "coherence")}
    records = read_jsonl(args.input)[:args.limit]
    if args.dry_run:
        prompts = [prompt for record in records for prompt in build_prompts(templates, record).values()]
        print("\n\n========== next call ==========\n\n".join(prompts[:2]))
        print(f"\n{len(prompts)} calls, about {sum(map(len, prompts)) // 4} input tokens (characters / 4)")
        return 0

    from src.llm import LLMClient  # imported here so --dry-run works without a key

    client = LLMClient(model=args.model, provider=args.provider, reasoning=REASONING[args.reasoning],
                       cache_dir=args.cache_dir, log_path=args.log)
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda record: judge(client, templates, record), records))

    today = date.today().isoformat()
    done = [{"id": row["id"], "annotator": args.model, "date": today, "provider": args.provider or "any",
             "prompt_version": PROMPT_VERSION, "labels": row["labels"]} for row in results if "labels" in row]
    failed = [row for row in results if "error" in row]
    write_jsonl(args.output, done)
    for row in failed:
        print(f"{row['id']}: FAILED, {row['error'][:200]}")
    stats = client.stats()
    print(f"{len(done)} of {len(records)} dialogues scored -> {args.output}")
    print(f"format retries: {sum(row['retries'] for row in results)}, "
          f"values set by the fixed rule: {sum(row.get('rule_fixes', 0) for row in results)}, "
          f"API calls: {stats['api_calls']}, cached: {stats['cached']}, cost: {stats['cost_usd']:.4f} USD, "
          f"API seconds: {stats['api_seconds']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
