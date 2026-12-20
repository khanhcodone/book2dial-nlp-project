"""Cohen's kappa between annotators, per criterion, for pilot and cross-check files.

Each input line is one dialogue: {"id", "annotator", "date", "labels": [{criterion: 0/1}, ...]}.
Every two files are compared. Coherence of the first pair must be null and is left out.

Example:
    python -m src.annotate.kappa --files pilot_by_A.jsonl pilot_by_C.jsonl \
        --output kappa.csv --disagreements disagreements.csv
"""
import argparse
import csv
import itertools
import json

CRITERIA = ["answer_relevance", "informativeness", "groundedness", "coherence",
            "factual_consistency", "answerability", "specificity"]


def load(path):
    """Return (annotator, {(dialogue id, pair number): labels}); stop on invalid labels."""
    names, pairs, errors = set(), {}, []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            names.add(row["annotator"])
            for number, labels in enumerate(row["labels"], 1):
                key = (row["id"], number)
                where = f"{path}: {row['id']} pair {number}"
                if key in pairs:
                    errors.append(f"{where}: scored twice")
                if set(labels) != set(CRITERIA):
                    errors.append(f"{where}: wrong criteria names")
                    continue
                for name in CRITERIA:
                    value = labels[name]
                    if name == "coherence" and number == 1:
                        if value is not None:
                            errors.append(f"{where}: coherence of the first pair must be null")
                    elif type(value) is not int or value not in (0, 1):
                        errors.append(f"{where}: {name} is {value!r}, expected 0 or 1")
                if labels["answerability"] == 0 and labels["factual_consistency"] != 0:
                    errors.append(f"{where}: answerability is 0, so factual_consistency must be 0")
                pairs[key] = labels
    if len(names) != 1 or not all(names):
        errors.append(f"{path}: expected one annotator name, found {sorted(names)}")
    if errors:
        more = [f"... and {len(errors) - 10} more"] if len(errors) > 10 else []
        raise SystemExit("\n".join(errors[:10] + more))
    return names.pop(), pairs


def cohen_kappa(a, b):
    """Kappa for two lists of 0/1, or None when chance agreement is 1 (or there is no data)."""
    n = len(a)
    if n == 0:
        return None
    ones_a, ones_b = sum(a), sum(b)
    # Integer counts keep the "chance agreement is 1" test exact.
    expected = ones_a * ones_b + (n - ones_a) * (n - ones_b)
    if expected == n * n:
        return None
    observed = sum(x == y for x, y in zip(a, b))
    return (observed * n - expected) / (n * n - expected)


def compare(first, second):
    """Return (summary rows, disagreement rows) for two loaded files."""
    (name_a, pairs_a), (name_b, pairs_b) = first, second
    if name_a == name_b:
        raise SystemExit(f"Both files have the annotator name {name_a!r}")
    if set(pairs_a) != set(pairs_b):
        raise SystemExit(f"{name_a} and {name_b} scored different pairs: "
                         f"{sorted(set(pairs_a) ^ set(pairs_b))}")
    summary, differences, all_a, all_b = [], [], [], []

    def add(criterion, a, b):
        kappa = cohen_kappa(a, b)
        summary.append({
            "annotator_1": name_a, "annotator_2": name_b, "criterion": criterion, "n": len(a),
            "ones_1": sum(a), "ones_2": sum(b),
            "agreement": f"{sum(x == y for x, y in zip(a, b)) / len(a):.3f}" if a else "n/a",
            "kappa": "n/a" if kappa is None else f"{kappa:.3f}"})

    for criterion in CRITERIA:
        a, b = [], []
        for key in sorted(pairs_a):
            x, y = pairs_a[key][criterion], pairs_b[key][criterion]
            if x is None:
                continue
            a.append(x)
            b.append(y)
            if x != y:
                differences.append({"id": key[0], "pair": key[1], "criterion": criterion,
                                    "annotator_1": name_a, "label_1": x,
                                    "annotator_2": name_b, "label_2": y})
        add(criterion, a, b)
        all_a += a
        all_b += b
    add("all_pooled", all_a, all_b)
    return summary, differences


def write_csv(path, rows, fields):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--files", nargs="+", required=True, help="two or more annotator files")
    parser.add_argument("--output", help="CSV with the kappa table")
    parser.add_argument("--disagreements", help="CSV with every label that differs")
    args = parser.parse_args()
    if len(args.files) < 2:
        parser.error("--files needs at least two files")

    summary, differences = [], []
    for first, second in itertools.combinations([load(path) for path in args.files], 2):
        rows, different = compare(first, second)
        summary += rows
        differences += different

    print(f"{'annotators':<24}{'criterion':<22}{'n':>4}{'ones':>10}{'agree':>8}{'kappa':>8}")
    for r in summary:
        print(f"{r['annotator_1'] + ' / ' + r['annotator_2']:<24}{r['criterion']:<22}{r['n']:>4}"
              f"{str(r['ones_1']) + ' / ' + str(r['ones_2']):>10}{r['agreement']:>8}{r['kappa']:>8}")
    print(f"{len(differences)} labels differ")
    if args.output:
        write_csv(args.output, summary, ["annotator_1", "annotator_2", "criterion", "n", "ones_1",
                                         "ones_2", "agreement", "kappa"])
    if args.disagreements:
        write_csv(args.disagreements, differences, ["id", "pair", "criterion", "annotator_1",
                                                    "label_1", "annotator_2", "label_2"])


if __name__ == "__main__":
    main()
