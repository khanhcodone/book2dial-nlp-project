# data/

| Folder | Content | Committed? |
|---|---|---|
| `splits/` | `train.jsonl`, `dev.jsonl`, `test.jsonl` (split by dialogue, seed 42) | yes |
| `group/<A\|B\|C\|D>/dialogues.jsonl` | the group dataset, at least 250 QA pairs per member | yes |
| `group/<A\|B\|C\|D>/` other files | filled review sheet and its report, pilot and cross-check labels, time log (`docs/annotation_guideline.md`, section 5) | yes |
| `group/example.jsonl` | one hand-written line that shows every field; not part of the dataset | yes |
| `group/raw/` | raw generator output and trials | no (git-ignored) |
| `raw_openstax/` | raw pages downloaded from OpenStax | no (git-ignored, fetch again with the crawler) |

The paper's own data stays in `example_textbook_data/` and `generated_dataset/`.

## Group dataset schema
One line is one dialogue with 6 QA pairs. One sample is one QA pair.

| Field | Content |
|---|---|
| `id` | `g03_<A\|B\|C\|D>_0001`, unique |
| `title`, `context` | chapter title and the full subsection text |
| `history` | `[q1, a1, q2, a2, ...]`, same text as `qas` |
| `qas` | list of `{question, answer: {text}}` |
| `uid` | unique id of the dialogue |
| `source` | `{title, url, license, ai_clause}`; `ai_clause` says what the book states about AI use |
| `generator` | at least `{model, date}`; `llm_parts` names the chapter parts that an LLM wrote for the student, if any |
| `synthetic` | always `true` |
| `annotator` | member code of the person who decided `labels`; empty before annotation |
| `labels` | empty, or one object per QA pair with the 7 criteria (`docs/annotation_guideline.md`) |
| `llm_labels` | list of `{model, date, labels}`, one entry per LLM |
| `date` | `YYYY-MM-DD` |

Check a file before every pull request:
```bash
python -m src.collect.check_schema data/group/C/dialogues.jsonl
```
