# src/

Source code written by the group. The paper's original code stays in `Persona_models/` and `metrics/`.
Run scripts from the repository root, for example `python -m src.split`.

| Module | Purpose | Planned owner |
|---|---|---|
| `normalize.py` | shared text normalization used by every method | A |
| `split.py` | 80/10/10 split by dialogue, stratified by domain, seed 42 | A |
| `evaluate.py` | BLEU (sacrebleu), ROUGE-L, BERTScore | A |
| `convert_for_metrics.py` | convert dialogues to `{context, dialogue}` for `metrics/` | D (Long) |
| `baselines/` | `lead_k.py`, `tfidf.py` (A) · `w2v_rf.py` (B) · `bilstm.py` (C) · `t5.py` (D) | A, B, C, D |
| `llm/` | `client.py` (wrapper: base_url, temperature 0, cache, retry, cost log), `zero_shot.py` (B), `few_shot.py` (C) | C, B |
| `collect/` | `book_parser.py` + one adapter per book in `books/`, `dedup.py`, `generate_dialogs.py`, `finalize_group.py`, `check_schema.py` | B, C |
| `annotate/` | `llm_judge.py` (LLM labeling), `kappa.py` (agreement) | C |

## Adding a method (M1-M4)
Work on a branch named `feat/<topic>-<A|B|C|D>` and open a pull request into `main`.
1. Copy `src/baselines/_template.py` to `src/baselines/<method>.py`, then replace `fit` and `predict`.
2. Run it on dev and score it with `src.evaluate` (commands in the template docstring).
3. Fill in your row in `results/results_table.md`. Do not edit the rows of other members.

## Book parsing and dedup
```bash
python -m src.collect.book_parser --book is_business --input <book>.epub --output data/raw_books/is_business.json
python -m src.collect.dedup --book is_business --input-json data/raw_books/is_business.json \
    --output-json data/raw_books/is_business_dedup.json
```
The dedup output is the `--input` of `generate_dialogs`. For another book, add `src/collect/books/<book>.py` with a function
`extract_chapters(epub_path)` that returns one dict per chapter: `title`, `introduction`, `summary`, `objectives`,
`bold_terms`, `concepts` and `sections` (a list of `{title, text}`). Only EPUB input is supported.
Before generating, check the chapter titles and that list items (`<li>`) are kept in the section text.

## LLM client and dialogue generation (done)
Put `OPENROUTER_API_KEY` (and optionally `LLM_MODEL`) in a local `.env` (see `.env.example`), then:
```bash
pip install -r requirements.txt
# Generate Persona dialogues (info level high | medium | low), 6 QA pairs per subsection
python -m src.collect.generate_dialogs --input example_textbook_data/example.json \
    --output data/group/raw/example_high.jsonl --info high --model <model-id> --limit 2
# --reasoning off (default) | on | default : the model's thinking mode, recorded in the output
python -m src.collect.generate_dialogs --check-prompts                 # prompts identical to Persona_models/
python -m src.collect.generate_dialogs --dump-prompts prompts/persona_v1
# persona_v1 (default) is the paper's prompt; persona_v2 adds the group's rules: short, on-topic questions and plain, grounded answers
python -m src.collect.generate_dialogs --prompt-version persona_v2 --dump-prompts prompts/persona_v2
# Group dialogues: everyone uses this prompt version, level and model (paid model, about 0.0025 USD per dialogue)
python -m src.collect.generate_dialogs --input data/raw_books/<book>_dedup.json \
    --output data/group/raw/<member>_<book>_high.jsonl --info high --prompt-version persona_v2 \
    --model google/gemma-4-31b-it --limit 3
```
In other scripts: `from src.llm import LLMClient; LLMClient(model=...).chat(prompt)` returns an `LLMResult`
(text, tokens, cost, latency, cached, error). Calls use temperature 0, are cached in `cache/llm/` (git-ignored),
are retried at most 3 times, and are logged to the CSV given as `log_path` (`results/llm_calls.csv` in the generator).
Only valid outputs are cached: an empty output or one cut off by the token limit is marked invalid and not cached.

Student turns are checked before they are stored: a turn that starts with `Teacher:` / `Answer:` or contains no `?`
is rejected (the paper's released data has 139 such turns). The generator then asks again at most 2 times, adding a
numbered note to the end of the original prompt, so each retry has its own cache key and stays reproducible. The
number of rejected turns is written to each record (`rejected_student_turns`) and to `results/generation_stats.csv`
(parsing and dedup counts go to `results/pipeline_stats.csv`, which has different columns).

Add the group fields (`id` = `g03_<A|B|C|D>_0001`, `source`, `date`, empty `annotator` / `labels` / `llm_labels`):
```bash
python -m src.collect.finalize_group --input data/group/raw/<file>.jsonl --output data/group/C/dialogues.jsonl \
    --member C --source-title "<book title>" --source-url "<book url>" --license "<license>" \
    --ai-clause "<what the book says about AI use>"
python -m src.collect.check_schema data/group/C/dialogues.jsonl
```
An existing output file is not overwritten, because it may contain labels. To add the next batch, pass
`--append --start <next id number>`.

Rules: every script takes input and output paths as arguments, uses seed 42, and never contains a key.
See `.claude/rules/project-rules.md`.
