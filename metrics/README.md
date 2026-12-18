# Dialogue quality metrics

Maintainer: Long (work item D).

These scripts are adapted from the upstream Book2Dial metric implementations. Coverage and density use the Newsroom greedy fragment algorithm through the local `fragments.py` helper; this avoids the unrelated Newsroom web application and its Unix-only `fcntl` dependency on Windows.
They read one dialogue per JSONL line in the format `{"context": "...", "dialogue": ["question", "answer", ...]}`.
Use the shared converter for released datasets, generated group data, or the turn-level split files:

```bash
python -m src.convert_for_metrics --input data/group/dialogues.jsonl --output data/group/metrics.jsonl
python metrics/Answerable.py --file_path data/group/metrics.jsonl --output_path results/answerable.csv --device cpu
```

Released upstream dialogue files omit `context`; provide their aligned textbook JSON to restore it. The converter verifies row counts and titles before attaching contexts:

```powershell
python -m src.convert_for_metrics `
  --input generated_dataset/business_Persona_high_info.jsonl `
  --textbook-json example_textbook_data/business_train_full.json `
  --output results/business_metrics.jsonl
```

For split files, run the converter separately for each split. It combines the QA rows for each `uid` into a single dialogue. For records with `qas` or `history`, it writes one output line per input dialogue. The converter rejects missing contexts, empty turns, duplicate IDs, malformed JSON and incomplete QA pairs.

All scripts accept `--file_path`, `--output_path`, and `--device {cpu,gpu}`. Model based metrics load their models on the selected device. Each CSV contains one metric value per dialogue, following the script's header row. `BF1_qt_at.py` scores each question against its paired answer; `BF1_qt_a_t-1.py` scores each question after the first against the preceding answer; `BF1_qt_previous_a.py` compares each later question against all prior answers. `Coverage.py` and `Density.py` measure extractive overlap with the context, `one_minus_overlap.py` measures answer novelty, `Answerable.py` estimates answerability, `QFactScore.py` combines context alignment and answer relevance, and `QuestEval.py` scores question-answer alignment.

## Environment setup

Use a separate Python 3.11 virtual environment for metrics. The project `.venv` uses Transformers 5.23.0, while this metrics environment pins Transformers 4.48.3 for compatibility with QuestEval. Do not install these metric dependencies into the project `.venv`.

```powershell
py -3.11 -m venv metrics/.venv
.\metrics\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r metrics/requirements.txt
# QuestEval's package metadata pins obsolete Transformers and spaCy versions.
pip install --no-deps git+https://github.com/ThomasScialom/QuestEval.git@241a1aa10a47977ad5de091b0aa15f787cee3098
python -m pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

The first model-backed run may download model weights and NLTK WordNet data.

## QFactScore: dev comparison

Appendix C.4 defines QFactScore as the weighted sum
`α · cos(QA(q, S), a) + β · cos(q, a)` with `α = β = 1`. The implementation uses `distilbert-base-cased-distilled-squad` for `QA(q, S)` and `msmarco-distilbert-cos-v5` for both cosine similarities. This is a sum of two similarities, not a probability constrained to `[0, 1]`; the formula was not changed to match the paper.

These scores use the 89 complete dev dialogues (534 QA pairs), before `src/split.py` started to drop invalid student questions (the current dev split has 523 QA pairs). Complete dialogues are kept here because the paper scores full dialogues and the coherence metrics need consecutive turns.

On these dialogues, QFactScore has mean `0.9970`, median `0.9886`, standard deviation `0.1285`, interquartile range `0.9026–1.0967`, and range `0.7378–1.2668`. Domain means are similarly close: business `0.9831` (n=12), math `1.0124` (n=14), science `1.0229` (n=23), social science `0.9809` (n=40). Per-dialogue scores are saved in `results/metrics_dev/qfactscore_dev.csv`.

| Per-dialogue score | Count |
|---|---:|
| 0.70–0.79 | 5 |
| 0.80–0.89 | 17 |
| 0.90–0.99 | 24 |
| 1.00–1.09 | 22 |
| 1.10–1.19 | 16 |
| 1.20–1.29 | 5 |

The paper reports `0.75` in Table 2, while this dev split averages `0.9970`. The observed dev distribution is spread across all four domains and is consistent with the Appendix C.4 sum formula. The discrepancy is real, but these results do not establish its cause; the dev split and paper's reported aggregate are not identical evaluation sets. We retain both values and do not rescale or alter the formula.
