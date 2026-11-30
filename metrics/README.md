# Dialogue quality metrics

Maintainer: Long (work item D).

These scripts are adapted from the upstream Book2Dial metric implementations. Coverage and density use the Newsroom greedy fragment algorithm through the local `fragments.py` helper; this avoids the unrelated Newsroom web application and its Unix-only `fcntl` dependency on Windows.
They read one dialogue per JSONL line in the format `{"context": "...", "dialogue": ["question", "answer", ...]}`.
Use the shared converter for released datasets, generated group data, or the turn-level split files:

```bash
python -m src.convert_for_metrics --input data/group/dialogues.jsonl --output data/group/metrics.jsonl
python metrics/Answerable.py --file_path data/group/metrics.jsonl --output_path results/answerable.csv --device cpu
```

For split files, run the converter separately for each split. It combines the QA rows for each `uid` into a single dialogue. For records with `qas` or `history`, it writes one output line per input dialogue. The converter rejects missing contexts, empty turns, duplicate IDs, malformed JSON and incomplete QA pairs.

All scripts accept `--file_path`, `--output_path`, and `--device {cpu,gpu}`. Model based metrics load their models on the selected device. Each CSV contains one metric value per dialogue, following the script's header row. `BF1_qt_at.py` scores each question against its paired answer; `BF1_qt_a_t-1.py` scores each question after the first against the preceding answer; `BF1_qt_previous_a.py` compares each later question against all prior answers. `Coverage.py` and `Density.py` measure extractive overlap with the context, `one_minus_overlap.py` measures answer novelty, `Answerable.py` estimates answerability, `QFactScore.py` combines context alignment and answer relevance, and `QuestEval.py` scores question-answer alignment.

Use Python 3.11. Install metric dependencies with `pip install -r metrics/requirements.txt`. QuestEval's upstream package pins obsolete versions of Transformers and spaCy, so install its source without replacing the compatible dependencies:

```bash
pip install --no-deps git+https://github.com/ThomasScialom/QuestEval.git
python -m spacy download en_core_web_sm
```

The first model-backed run may download model weights and NLTK WordNet data.
