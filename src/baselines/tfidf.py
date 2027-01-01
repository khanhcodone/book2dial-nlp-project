"""Template for a method script (M1-M4). Copy it, do not edit it in place.

Same arguments and output format as ``lead_k.py``, so ``src.evaluate`` can score every
method the same way:

    python -m src.baselines.<method> --train data/splits/train.jsonl \
        --input data/splits/dev.jsonl --output results/<id>_dev_predictions.jsonl
    python -m src.evaluate --gold data/splits/dev.jsonl \
        --pred results/<id>_dev_predictions.jsonl --output results/<id>_dev_scores.json

Input rows (written by ``src.split``): ``id, uid, domain, section_id, title, context,
history`` (list of ``{question, answer}``), ``question`` and ``reference``.
Output rows: ``{"id": ..., "prediction": ...}``, one per input row, in the same order.

Rules: tune on dev only, run test once, seed 42. ``reference`` is removed from the input
rows before ``predict`` is called, so a method cannot read the gold answer by mistake.

To do in your copy: replace ``fit``, ``predict`` and this docstring.
"""
import argparse
import json
import random
from pathlib import Path

from src.normalize import normalize


def fit(train_rows, seed):
    """Train on the train split and return the model (``train_rows`` is empty without --train)."""
    return None  # TODO: replace


def predict(model, row):
    """Return the teacher answer for one sample, as a string."""
    return " ".join(row["context"].split()[:20])  # TODO: replace (placeholder, not a real method)


def read_rows(path):
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    if not rows:
        raise ValueError(f"No samples found in {path}")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate ids in {path}")
    return rows


def generate_predictions(rows, model):
    predictions = []
    for row in rows:
        visible = {key: value for key, value in row.items() if key != "reference"}
        prediction = predict(model, visible)
        if not isinstance(prediction, str):
            raise TypeError(f"{row['id']}: predict must return a string")
        predictions.append({"id": row["id"], "prediction": normalize(prediction, "answer")})
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True, help="split to predict, e.g. dev.jsonl")
    parser.add_argument("--output", type=Path, required=True, help="predictions JSONL")
    parser.add_argument("--train", type=Path, help="train split, if the method learns from data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)  # also seed numpy / torch here if the method uses them
    rows = read_rows(args.input)
    train_rows = read_rows(args.train) if args.train else []
    shared = {row["uid"] for row in train_rows} & {row["uid"] for row in rows}
    if shared:
        raise ValueError(f"{len(shared)} dialogues are in both --train and --input")

    predictions = generate_predictions(rows, fit(train_rows, args.seed))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        for row in predictions:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    empty = sum(not row["prediction"] for row in predictions)
    print(f"Wrote {len(predictions)} predictions ({empty} empty) to {args.output}")


if __name__ == "__main__":
    main()
