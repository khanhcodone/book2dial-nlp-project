# src/

Source code written by the group. The paper's original code stays in `Persona_models/` and `metrics/`.
Run scripts from the repository root, for example `python -m src.split`.

**On Windows (PowerShell)**, run this once in every new window. Without it, Python may stop with a `UnicodeEncodeError`
when it prints a character that the Windows encoding does not have:
```powershell
$env:PYTHONUTF8 = "1"
```
The commands below are written for bash. PowerShell does not accept the `\` at the end of a line: put the whole command on
one line, or replace each `\` with a backtick (`` ` ``).

| Module | Purpose | Planned owner |
|---|---|---|
| `normalize.py` | shared text normalization used by every method | A |
| `split.py` | 80/10/10 split by dialogue, stratified by domain, seed 42 | A |
| `evaluate.py` | BLEU (sacrebleu), ROUGE-L, BERTScore | A |
| `convert_for_metrics.py` | convert dialogues to `{context, dialogue}` for `metrics/` | D (Long) |
| `baselines/` | `lead_k.py`, `tfidf.py` (A) · `w2v_rf.py` (B) · `bilstm.py` (C) · `t5.py` (D) | A, B, C, D |
| `llm/` | `client.py` (wrapper: base_url, temperature 0, cache, retry, cost log), `zero_shot.py` (B), `few_shot.py` (C) | C, B |
| `collect/` | `book_parser.py` + one adapter per book in `books/`, `dedup.py`, `generate_dialogs.py`, `finalize_group.py`, `check_schema.py` | B, C |
| `annotate/` | `llm_judge.py` (LLM labeling), `review.py` (scoring by people, final labels), `kappa.py` (agreement) | C |

## Adding a method (M1-M4)
Work on a branch named `feat/<topic>-<A|B|C|D>` and open a pull request into `main`.
1. Copy `src/baselines/_template.py` to `src/baselines/<method>.py`, then replace `fit` and `predict`.
2. Run it on dev and score it with `src.evaluate` (commands in the template docstring).
3. Fill in your row in `results/results_table.md`. Do not edit the rows of other members.

## BiLSTM encoder-decoder (M3)
`baselines/bilstm.py` trains a pointer-generator network (See et al., 2017, without the coverage loss) from scratch on the
train split. It reads the section title and the question, the previous answer, and the first 400 subwords of the textbook
text. For every word, a gate chooses between its own vocabulary (8,000 subwords, learned on train) and a word copied from
the input.
```bash
# Training takes 15 to 20 minutes per seed on a laptop GPU with 4 GB.
python -m src.baselines.bilstm --train data/splits/train.jsonl --input data/splits/dev.jsonl \
    --output results/m3_seed42_dev_predictions.jsonl --checkpoint checkpoints/m3_seed42.pt --seed 42
python -m src.evaluate --gold data/splits/dev.jsonl --pred results/m3_seed42_dev_predictions.jsonl \
    --output results/m3_seed42_dev_scores.json
```
Do the same with the seeds 43 and 44, and report the mean and the standard deviation. For the GPU, install the CUDA build
in a separate environment: `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132`.

If the checkpoint exists, it is loaded and nothing is trained. This also works without a GPU, and it is how the test split
is run. Keep the checkpoints: git ignores them, and training again on a GPU gives slightly different weights.

The way of writing the answer was chosen by BLEU on dev with seed 42, and is now the default:

| Setting | BLEU | ROUGE-L |
|---|---:|---:|
| `--beam 1 --no-repeat 3` | 25.78 | 0.3804 |
| `--beam 1 --no-repeat 5` | 26.63 | 0.3888 |
| `--beam 1 --no-repeat 8` (chosen) | **26.99** | 0.3911 |
| `--beam 4 --no-repeat 3` | 22.72 | 0.3915 |
| `--beam 4 --no-repeat 5` | 26.02 | 0.4125 |
| `--beam 4 --no-repeat 8` | 26.39 | **0.4135** |

`--no-copy` trains the model without copying. With seed 42, BLEU then falls from 26.99 to 16.29.

## LLM answers: few-shot (L2) and zero-shot (L1)
`llm/few_shot.py` answers every question of a split with an LLM. It finds the 3 train questions nearest to the question
(TF-IDF cosine) and puts them, with their textbook text and their answers, in front of it. The prompt is
`prompts/teacher_qa_v1/`. It needs `OPENROUTER_API_KEY` in `.env`:
```bash
# Costs about 0.11 USD for the 523 questions of dev. Add --dry-run to see the size of the run without paying.
python -m src.llm.few_shot --train data/splits/train.jsonl --input data/splits/dev.jsonl \
    --output results/l2_dev_predictions.jsonl --shots 3 --example-content \
    --model deepseek/deepseek-v4-flash-0731 --provider deepinfra/fp8
python -m src.evaluate --gold data/splits/dev.jsonl --pred results/l2_dev_predictions.jsonl \
    --output results/l2_dev_scores.json
```
The file `l2_dev_run.json` next to the predictions has the numbers for the table "LLM runs": model, date, invalid
outputs, cost and time per 1,000 samples.

For L1, use `--shots 0` with the same model and provider, so that L1 and L2 differ only in the examples.

The settings of L2 were chosen by BLEU on 17 dev dialogues (`--sample-dialogues 17`, 100 questions):

| Setting | BLEU | ROUGE-L |
|---|---:|---:|
| `--shots 0` | 9.85 | 0.2913 |
| `--shots 3` | 15.39 | 0.3342 |
| `--shots 3 --other-sections` | 16.21 | 0.3450 |
| `--shots 3 --example-content` (chosen) | **17.25** | **0.3496** |

## Book parsing and dedup
```bash
# Keep sections of at least 330 words (the default is 150), unless the group agrees on another length for your book
python -m src.collect.book_parser --book is_business --input <book>.epub --output data/raw_books/is_business.json \
    --min-words 330
python -m src.collect.dedup --book is_business --input-json data/raw_books/is_business.json \
    --output-json data/raw_books/is_business_dedup.json
```
The dedup output is the `--input` of the next step, or of `generate_dialogs` if the book has every chapter part. For
another book, add `src/collect/books/<book>.py` with a function `extract_chapters(epub_path)` that returns one dict per
chapter: `title`, `introduction`, `summary`, `objectives`, `bold_terms`, `concepts` and `sections` (a list of
`{title, text}`). Only EPUB input is supported.
Before generating, check the chapter titles, that list items (`<li>`) are kept in the section text, and that notes of
the web edition are gone (Pressbooks prints "One or more interactive elements has been excluded from this version").

## Chapter parts that a book does not have
The student in `generate_dialogs` sees the objectives, introduction, summary and key terms of the chapter. An LLM writes
the ones that the book does not have, and the report must say so:
```bash
# Shows the first prompt, the number of missing parts and the size of the run, without paying
python -m src.collect.fill_chapter_parts --input data/raw_books/<book>_dedup.json --book <book> --epub <book>.epub \
    --output data/group/raw/<book>_filled.json --model google/gemma-4-31b-it --dry-run
```
- To run it, leave out `--dry-run`. Try `--limit 3` first and read the result. Finished calls are not paid twice.
- The output is the `--input` of `generate_dialogs`. Keep it in `data/group/raw/`, because `dedup` compares a book with
  every file in `data/raw_books/`.
- The parts of a section are written from the other sections of its chapter, so that the student does not see the answers.
  They stay empty if those sections have fewer than 150 words together.
- `bold_terms` must hold terms only. If the book prints ordinary phrases in bold, return an empty list from
  `src/collect/books/<book>.py`, and the LLM picks the key terms.
- `llm_parts` in the output, and `generator.llm_parts` in the dialogues, list the parts that the LLM wrote. The script also
  prints how many parts come from the book and from the LLM. These are the numbers for the report.

## LLM client and dialogue generation (done)
Copy `.env.example` to `.env` and put your key after `OPENROUTER_API_KEY=`. `LLM_MODEL` in that file is the model of the
group dialogues (paid), and `--model` overrides it. If your `.env` is older, check that the name does not end in `:free`.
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
# (--input data/group/raw/<book>_filled.json if an LLM wrote the missing chapter parts)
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

Label the dialogues with two LLMs and a person (`docs/annotation_guideline.md`, section 5). Keep the working files in
`data/group/raw/`, which git ignores:
```bash
# 1. Everybody uses the same two models. Neither is from the family of the model that generated the dialogues.
#    Costs about 0.03 USD for 46 dialogues. Add --dry-run to see the size of the run without paying.
python -m src.annotate.llm_judge --input data/group/C/dialogues.jsonl --output data/group/raw/llm_labels_1.jsonl \
    --model qwen/qwen4-35b-a3b --provider coreweave/bf16
python -m src.annotate.llm_judge --input data/group/C/dialogues.jsonl --output data/group/raw/llm_labels_2.jsonl \
    --model deepseek/deepseek-v4-flash-0731 --provider deepinfra/fp8
# 2. Sheet with the pairs on which the models differ, plus 20% of the other pairs. It does not show the LLM labels.
python -m src.annotate.review review --input data/group/C/dialogues.jsonl \
    --llm data/group/raw/llm_labels_1.jsonl data/group/raw/llm_labels_2.jsonl --output data/group/raw/review_sheet
#    Open review_sheet.html in a browser and score with the keys 1 and 0. It works offline and saves the scores in that
#    browser. At the end, download the CSV and save it as data/group/C/review_sheet.csv.
# 3. After a person has filled in every score
python -m src.annotate.review merge --input data/group/C/dialogues.jsonl \
    --llm data/group/raw/llm_labels_1.jsonl data/group/raw/llm_labels_2.jsonl --member C \
    --sheet data/group/C/review_sheet.csv --report data/group/C/review_report.csv
python -m src.collect.check_schema data/group/C/dialogues.jsonl --require-labels
```
If the models were wrong in more than 15% of the checked pairs for a criterion, a person scores that criterion for all
pairs. Commit the filled sheet and the report with the dialogues, because they show what a person decided.

For a pilot round or the cross-check, `python -m src.annotate.review sheet --ids <id> ...` (or `--sample 5`) makes a sheet
of whole dialogues with the same scoring page, `review labels` turns the filled sheet into a labels file, and
`src.annotate.kappa` compares two of them. Send the empty sheet to the scorer of the cross-check, who must not open
`dialogues.jsonl`, because it already holds the labels.

Dialogues that people already agreed on, such as the pilot, are not scored again: pass their labels to `review` and
`merge` with `--human <file>`. `--provider` keeps every call on one OpenRouter host. Without it, calls may run on hosts
with different quantization.

Rules: every script takes input and output paths as arguments, uses seed 42, and never contains a key.
See `.claude/rules/project-rules.md`.
