"""M2 baseline: Word2Vec sentence embeddings + Random Forest answer ranking."""
import argparse
import json
import math
import random
import re
from pathlib import Path

from src.normalize import normalize

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(\[])")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall((text or "").lower())


def split_sentences(context: str) -> list[str]:
    text = (context or "").strip()
    if not text:
        return []
    parts = [s.strip() for s in SENT_SPLIT_RE.split(text) if s.strip()]
    return parts or [text]


def _jaccard_tokens(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _build_w2v_model(corpus_tokens: list[list[str]], vector_size: int, seed: int):
    try:
        from gensim.models import Word2Vec  # type: ignore

        return (
            "gensim",
            Word2Vec(
                sentences=corpus_tokens,
                vector_size=vector_size,
                window=5,
                min_count=1,
                workers=1,
                sg=1,
                seed=seed,
                epochs=15,
            ),
        )
    except ImportError:
        return ("fallback", None)


def _doc_vector(tokens: list[str], backend, vector_size: int) -> list[float]:
    kind, model = backend
    if kind == "gensim" and model is not None:
        kv = model.wv
        vecs = [kv[t] for t in tokens if t in kv]
        if vecs:
            dims = len(vecs[0])
            return [sum(v[i] for v in vecs) / len(vecs) for i in range(dims)]
        return [0.0] * vector_size

    vec = [0.0] * vector_size
    if not tokens:
        return vec
    for tok in tokens:
        h = hash(tok)
        idx = abs(h) % vector_size
        sign = 1.0 if (h & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _row_query_text(row: dict) -> str:
    hist = row.get("history") or []
    prev_ans = hist[-1].get("answer", "") if hist else ""
    return f"{row.get('question', '')} {prev_ans}".strip()


def _sentence_features(
    sent: str, query_text: str, pos: int, total: int, backend, vector_size: int
) -> list[float]:
    s_toks = tokenize(sent)
    q_toks = tokenize(query_text)
    s_set, q_set = set(s_toks), set(q_toks)
    s_vec = _doc_vector(s_toks, backend, vector_size)
    q_vec = _doc_vector(q_toks, backend, vector_size)
    cos_sim = _cosine(s_vec, q_vec)
    overlap = len(s_set & q_set) / (len(q_set) or 1)
    jaccard = _jaccard_tokens(s_set, q_set)
    rel_pos = pos / max(total, 1)
    length_norm = min(len(s_toks) / 40.0, 1.0)
    return [cos_sim, overlap, jaccard, rel_pos, length_norm]


def fit(train_rows, seed):
    """Train Word2Vec + Random Forest sentence ranker on train split."""
    vector_size = 100
    corpus: list[list[str]] = []
    for row in train_rows:
        corpus.append(tokenize(_row_query_text(row)))
        for sent in split_sentences(row.get("context", "")):
            toks = tokenize(sent)
            if toks:
                corpus.append(toks)

    backend = _build_w2v_model(corpus, vector_size=vector_size, seed=seed)

    X, y = [], []
    for row in train_rows:
        ref = row.get("reference") or ""
        ref_set = set(tokenize(ref))
        sents = split_sentences(row.get("context", ""))
        if not sents:
            continue
        query_text = _row_query_text(row)
        scores = [_jaccard_tokens(set(tokenize(s)), ref_set) for s in sents]
        best_score = max(scores) if scores else 0.0
        for idx, (sent, sc) in enumerate(zip(sents, scores)):
            X.append(_sentence_features(sent, query_text, idx, len(sents), backend, vector_size))
            y.append(1 if (best_score > 0.0 and sc >= max(0.25, best_score * 0.7)) else 0)

    clf = None
    if X and len(set(y)) > 1:
        try:
            from sklearn.ensemble import RandomForestClassifier  # type: ignore

            clf = RandomForestClassifier(
                n_estimators=150,
                random_state=seed,
                n_jobs=-1,
                class_weight="balanced_subsample",
            )
            clf.fit(X, y)
        except ImportError:
            clf = None

    return {"backend": backend, "vector_size": vector_size, "clf": clf}


def predict(model, row):
    """Rank sentences in context using Word2Vec + Random Forest and return top answer."""
    sents = split_sentences(row.get("context", ""))
    if not sents:
        return ""

    backend = model["backend"]
    vector_size = model["vector_size"]
    clf = model["clf"]
    query_text = _row_query_text(row)
    feats = [
        _sentence_features(sent, query_text, idx, len(sents), backend, vector_size)
        for idx, sent in enumerate(sents)
    ]

    if clf is not None:
        probs = clf.predict_proba(feats)
        pos_idx = list(clf.classes_).index(1) if 1 in clf.classes_ else 0
        scored = [(float(p[pos_idx]), idx) for idx, p in enumerate(probs)]
    else:
        scored = [(f[0] + 0.5 * f[1], idx) for idx, f in enumerate(feats)]

    scored.sort(key=lambda item: (-item[0], item[1]))
    best_idx = scored[0][1]
    selected = sents[best_idx : min(best_idx + 2, len(sents))]
    return " ".join(selected)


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

    random.seed(args.seed)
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
