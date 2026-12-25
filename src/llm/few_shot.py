"""L2: few-shot LLM baseline. The examples are the train questions nearest to the question.

    python -m src.llm.few_shot --train data/splits/train.jsonl --input data/splits/dev.jsonl \
        --output results/l2_dev_predictions.jsonl --shots 3 --example-content \
        --model deepseek/deepseek-v4-flash-0731 --provider deepinfra/fp8
    python -m src.evaluate --gold data/splits/dev.jsonl \
        --pred results/l2_dev_predictions.jsonl --output results/l2_dev_scores.json

``--shots 0`` sends the same prompt without examples, which is the zero-shot baseline (L1).

Nearest means the highest TF-IDF cosine similarity between the questions. A train dialogue gives at
most one example, because its questions are about the same subsection. The nearest example comes last,
right before the question. The splits are made by dialogue, and a textbook section has several dialogues,
so an example can come from another part of the same section. ``--other-sections`` leaves these out.

``question.txt`` is the teacher prompt of the paper, cut to the fields that the splits contain. A call
that fails gives an empty prediction and counts as invalid.

This costs money. Check the size of the run with ``--dry-run`` (no API call), and choose the settings on
a few dev dialogues with ``--sample-dialogues``. Finished calls are cached, so a second run only repeats
the calls that failed.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from src.annotate.llm_judge import REASONING, fill, write_jsonl
from src.baselines._template import read_rows
from src.collect.persona_prompts import format_history
from src.normalize import normalize

PROMPT_VERSION = "teacher_qa_v1"
PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts"
MAX_TOKENS = 1024  # the longest train answer has 372 words
# Words only: a section number such as "4-2" would match questions about unrelated books.
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
QUOTED = re.compile(r'\s*["“]([^"“”]*)["”]\s*')


class NearestQuestions:
    """TF-IDF index over the train questions (log term frequency, smoothed idf, cosine)."""

    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows
        counts = [Counter(WORD.findall(row["question"].lower())) for row in rows]
        frequency = Counter(word for count in counts for word in count)
        self.idf = {word: math.log((1 + len(rows)) / (1 + n)) + 1 for word, n in frequency.items()}
        self.postings = defaultdict(list)  # word -> [(row number, weight)]
        for number, count in enumerate(counts):
            for word, weight in self._weights(count).items():
                self.postings[word].append((number, weight))

    def _weights(self, count: Counter) -> dict[str, float]:
        """Weights of one question, scaled to length 1. Words that train does not contain are ignored."""
        weights = {word: (1 + math.log(n)) * self.idf[word] for word, n in count.items() if word in self.idf}
        length = math.sqrt(sum(weight * weight for weight in weights.values()))
        return {word: weight / length for word, weight in weights.items()}

    def search(self, question: str, k: int, skip_title: str | None = None) -> list[tuple[float, dict]]:
        """Return the ``k`` nearest rows with their similarity, nearest first, one per dialogue."""
        scores = defaultdict(float)
        for word, weight in self._weights(Counter(WORD.findall(question.lower()))).items():
            for number, other in self.postings[word]:
                scores[number] += weight * other
        found, dialogues = [], set()
        for number in sorted(range(len(self.rows)), key=lambda number: (-scores[number], number)):
            if len(found) == k:
                break
            row = self.rows[number]
            if row["uid"] not in dialogues and row["title"] != skip_title:
                dialogues.add(row["uid"])
                found.append((scores[number], row))
        return found


def readable(title: str) -> str:
    """``4-2-sustainability-and-business`` -> ``4-2 sustainability and business``."""
    number, words = re.match(r"((?:\d+-)*)(.*)", title).groups()
    return f"{number.strip('-')} {words.replace('-', ' ')}".strip()


def build_prompt(templates: dict[str, str], row: dict, examples: list[dict], with_content: bool) -> str:
    """Return the prompt of one question. ``examples`` is ordered nearest first."""
    prompt = fill(templates["question"], question=row["question"], title=readable(row["title"]),
                  context=row["context"],
                  history=format_history([(turn["question"], turn["answer"]) for turn in row["history"]]))
    if not examples:
        return prompt
    blocks = []
    for number, example in enumerate(reversed(examples), start=1):
        content = (f"Subsection Title: {readable(example['title'])}\nSubsection Content: {example['context']}\n"
                   if with_content else "")
        blocks.append(f"Example {number}\n{content}"
                      f"Student: {example['question']}\nTeacher: {example['reference']}")
    return fill(templates["examples"], examples="\n\n".join(blocks)) + prompt


def clean(text: str) -> str:
    """Remove quotes around the whole answer and Markdown bold, which the reference answers do not use."""
    quoted = QUOTED.fullmatch(text)
    return normalize((quoted[1] if quoted else text).replace("**", ""), "answer")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True, help="split to predict, e.g. dev.jsonl")
    parser.add_argument("--output", type=Path, required=True, help="predictions JSONL")
    parser.add_argument("--train", type=Path, help="train split, the only source of examples")
    parser.add_argument("--shots", type=int, default=3, help="examples per question (default 3, 0 = zero-shot)")
    parser.add_argument("--example-content", action="store_true",
                        help="also show the textbook subsection of each example")
    parser.add_argument("--other-sections", action="store_true",
                        help="take no example from the textbook section of the question")
    parser.add_argument("--sample-dialogues", type=int,
                        help="use only N random dialogues, and save their rows as <name>_gold.jsonl for src.evaluate")
    parser.add_argument("--seed", type=int, default=42, help="seed of --sample-dialogues")
    parser.add_argument("--model", required=True, help="model id")
    parser.add_argument("--provider", help="OpenRouter provider slug, so that every call uses the same host")
    parser.add_argument("--reasoning", choices=REASONING, default="off", help="thinking mode (default off)")
    parser.add_argument("--workers", type=int, default=4, help="parallel calls (default 4)")
    parser.add_argument("--cache-dir", default="cache/llm")
    parser.add_argument("--log", default="results/llm_calls.csv", help="per-call CSV log")
    parser.add_argument("--dry-run", action="store_true",
                        help="show the first prompt and the size of the run, then stop")
    args = parser.parse_args(argv)
    if args.shots < 0:
        parser.error("--shots must be 0 or more")
    if args.shots and not args.train:
        parser.error("--train is required for --shots above 0")

    rows = read_rows(args.input)
    name = args.output.stem.removesuffix("_predictions")
    if args.sample_dialogues:
        chosen = set(random.Random(args.seed).sample(sorted({row["uid"] for row in rows}), args.sample_dialogues))
        rows = [row for row in rows if row["uid"] in chosen]
        write_jsonl(args.output.with_name(f"{name}_gold.jsonl"), rows)

    examples = [[] for _ in rows]
    if args.shots:
        train = read_rows(args.train)
        for field in ("uid", "context"):
            if {row[field] for row in train} & {row[field] for row in rows}:
                raise ValueError(f"--train and --input share a {field}, so the examples could give answers away")
        index = NearestQuestions(train)
        examples = [[example for _, example in index.search(
            row["question"], args.shots, row["title"] if args.other_sections else None)] for row in rows]

    templates = {part: (PROMPT_DIR / PROMPT_VERSION / f"{part}.txt").read_text(encoding="utf-8")
                 for part in ("question", "examples")}
    prompts = [build_prompt(templates, {key: value for key, value in row.items() if key != "reference"},
                            found, args.example_content) for row, found in zip(rows, examples)]
    if args.dry_run:
        print(prompts[0])
        print(f"\n{len(prompts)} calls, about {sum(map(len, prompts)) // 4} input tokens (characters / 4)")
        return 0

    from src.llm import LLMClient  # imported here so --dry-run works without a key

    client = LLMClient(model=args.model, provider=args.provider, reasoning=REASONING[args.reasoning],
                       cache_dir=args.cache_dir, log_path=args.log)
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda prompt: client.chat(prompt, max_tokens=MAX_TOKENS), prompts))

    predictions = [clean(result.text) if result.ok else "" for result in results]
    write_jsonl(args.output, [{"id": row["id"], "prediction": text} for row, text in zip(rows, predictions)])
    invalid, stats = sum(not text for text in predictions), client.stats()
    # Cached results keep the cost and time of the original call, so a replay gives the same numbers.
    run = {
        "input": args.input.as_posix(), "samples": len(rows), "model": args.model,
        "provider": args.provider or "any", "prompt": PROMPT_VERSION, "shots": args.shots,
        "example_content": args.example_content, "other_sections": args.other_sections,
        "reasoning": args.reasoning, "temperature": 0,
        "date": date.today().isoformat(), "new_api_calls": stats["api_calls"], "cached_calls": stats["cached"],
        "invalid_outputs": invalid, "invalid_percent": round(100 * invalid / len(rows), 2),
        "cost_usd": round(sum(result.cost_usd or 0 for result in results), 6),
        "usd_per_1000_samples": round(1000 * sum(result.cost_usd or 0 for result in results) / len(rows), 4),
        "api_seconds_per_1000_samples": round(1000 * sum(result.latency_s for result in results) / len(rows), 1),
        "input_tokens": sum(result.prompt_tokens for result in results),
        "output_tokens": sum(result.completion_tokens for result in results),
    }
    args.output.with_name(f"{name}_run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    for row, result in zip(rows, results):
        if not result.ok:
            print(f"{row['id']}: no answer, {(result.error or 'empty or cut off')[:160]}")
    print(f"Wrote {len(predictions)} predictions ({invalid} empty) to {args.output}")
    print(f"new API calls: {stats['api_calls']}, cached: {stats['cached']}, paid now: {stats['cost_usd']:.4f} USD")
    return 1 if invalid else 0


if __name__ == "__main__":
    sys.exit(main())
