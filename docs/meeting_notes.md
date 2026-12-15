# Meeting Notes

## Members
The letters A-D are role codes used in the plan and in sample ids. Note that C and D swap between the two phases.

| Letter | Phase 1 (slides) | Phase 2 (code and data) |
|---|---|---|
| A | Chuan | Chuan |
| B | Vu | Vu |
| C | Long | Khanh |
| D | Khanh | Long |

### Phase 2 responsibilities
| Letter | Name | Main responsibilities |
|---|---|---|
| A | Chuan | split / normalize / evaluate, methods M0 + M1, section 6 (reproduce Persona), README |
| B | Vu | crawler + parser + dedup, method M2, LLM zero-shot (L1), annotation guideline |
| C | Khanh | LLM wrapper, fix Persona scripts, method M3, LLM few-shot (L2), LLM labeling + kappa |
| D | Long | convert_for_metrics + metrics, method M4, section 5, statistics (4.3), slides |

## Phase 1 plan: report slides
Goal: split the reading and research so that the phase 1 presentation slides can be finished. Slide format required by the lecturer: about 10 slides.

| # | Slide | Content required by the lecturer | Owner | Preparation steps (in order) |
|---|---|---|---|---|
| 1 | Title | paper, group, members | A (builds the shared frame for the whole deck) | Write the paper name (Book2Dial, ACL 2024 Findings), group name, student ids and members. |
| 2 | Motivation | why the problem matters | A | Read section 1 of the paper; write 2-3 bullets: educational dialogue data is scarce (privacy, cost), so generate it from textbooks. |
| 3 | Task card | input, output, examples | B | 1) Read section 3 and Fig 1-2. 2) Redraw Fig 2. 3) Pick 2 real examples from `generated_dataset/`. 4) Write the input / output (small JSON format). |
| 4 | Paper dataset | key statistics | B | 1) Read section 3.2, Table 5, Appendix A / E / F. 2) Write a counting script: 4 books, 889 dialogues (142 / 123 / 228 / 396), 5,334 QA pairs, mean lengths, % of what / which / why / how questions. |
| 5 | Metric | which metrics and why | B | 1) Run 1-2 repo metrics (Answerable, Density) on a small sample. 2) Record the reliability of each metric (r = 0.81; 0.35; Uptake saturated). 3) Write the reason for choosing each metric. |
| 6-7 | Related works | table and critique | C | 1) Read sections 2 and 4, Appendix C. 2) Find and verify at least 6 works on ACL Anthology (QuAC, CoQA, MathDial, CIMA, SimSeek, Dialogue Inpainting): method family, data, results, limitations. 3) Build a table grouped by family, plus a critique and "How Book2Dial differs". |
| 8 | Group's paper | main idea (preliminary) | C (idea and architecture), D (baseline results) | C: summarize the architectures of SimSeek / Inpainting / Persona. D: take Tables 2, 3, 4 in condensed form and comment (21% factually wrong, 26% repetitive). |
| 9 | Plan (1/2) | methods | D | 1) Read sections 5 and 7, Appendix G. 2) Draft the method plan: M0-M4 and L1-L3 (parts 2-3). |
| 10 | Plan (2/2) | data, assignment | D | 1) Draft the data plan (6-step pipeline, labeling, 250 samples per member). 2) Assignment table and timeline; collect the questions for the lecturer. |

## How to use this file
- One entry per weekly meeting. Keep it short: the substance fits in about 5 lines.
- Add the entry on the day of the meeting and commit it the same day.
- Record decisions, not discussion. Never write keys, passwords or personal data here.
- Update the contribution log at every meeting. The final contribution table (in %) is built from it and must be agreed by all members.

## Meeting template (copy for each meeting)
```
### Meeting N - YYYY-MM-DD (week X)
- Attendees / absent:
- Done since last meeting (one line per member):
  - A:
  - B:
  - C:
  - D:
- Decisions (what was agreed, and who decided):
- Blockers / questions for the lecturer:
- Action items:
  | Owner | Task | Due |
  |---|---|---|
- Next meeting (date, time, place or link):
```

## Meetings
<!-- Add new meetings below, newest last. -->

### Meeting 1 - 2026-11-05 (kick-off)
- Attendees / absent: all members present.
- Done since last meeting: not applicable.
- Decisions: purpose of the meeting is to split the reading and research so that the phase 1 report slides can be finished. Phase 1 roles assigned (see the Members table and the Phase 1 plan above).
- Blockers / questions for the lecturer: none recorded.
- Action items: each member prepares their slides following the Phase 1 plan.
- Next meeting: 2026-11-13, slide review.

### Meeting 2 - 2026-11-13 (slide review)
- Attendees / absent: all members present.
- Done since last meeting: slide content is finished (all members).
- Decisions: reviewed the slides together. The content part is done, so the next step is slide design.
- Blockers / questions for the lecturer: none recorded.
- Action items: design the slides.
- Next meeting: 2026-11-16.

### Meeting 3 - 2026-11-18 (phase 2 task assignment)
- Attendees / absent: to be filled in by the group.
- Done since last meeting: phase 1 slides finished and designed (see Meeting 2).
- Decisions: phase 2 roles assigned as in the "Phase 2 responsibilities" table above. C and D swap letters between the phases (C = Khanh, D = Long). Every member takes one basic method family, one LLM or optional part, 250 samples and a share of the shared infrastructure.
- Blockers / questions for the lecturer: none recorded.
- Action items (week 1 of the plan, shared infrastructure first):
  | Owner | Task | Due |
  |---|---|---|
  | A (Chuan) | Fixed split, shared `normalize()`, `evaluate.py`, M0 baseline | week 1 of the plan |
  | B (Vu) | Crawler and parser for the chosen textbook, dedup | week 1 of the plan |
  | C (Khanh) | Shared LLM client with cache and retries, fixed Persona scripts | week 1 of the plan |
  | D (Long) | `convert_for_metrics.py` and the `metrics/` environment | week 1 of the plan |
- Next meeting: to be set by the group.

### Meeting 4 - 2026-11-30 (progress check, book search)
- Attendees / absent: to be filled in by the group.
- Done since last meeting (from the git history on `main`):
  - A: split, normalize, evaluate and the M0 lead-1 baseline pushed.
  - B: Biology 2e crawler, parser and exact-hash dedup pushed.
  - C: shared LLM client and Persona generator pushed, 2 trial dialogues.
  - D: `convert_for_metrics.py` and the `metrics/` setup pushed on 2026-11-30 (`part D week 1`).
- Decisions: purpose of the meeting is to check that every member finished their part first. All four week-1 parts are on `main`. The plan for the next step is to find textbooks for the group dataset.
- Blockers / questions for the lecturer: none recorded.
- Action items: each member looks for candidate technical English textbooks for the group dataset and brings them to the next meeting.
  | Owner | Task | Due |
  |---|---|---|
  | All | Search for candidate textbooks (technical, English, reusable license) | next meeting |
- Next meeting: to be set by the group.

### Meeting 5 - 2026-12-15 (re-planning and task assignment)
- Attendees / absent: to be filled in by the group.
- Done since last meeting (from the git history, no member pushed anything after 2026-11-30):
  - A: split, normalize, evaluate and the M0 lead-1 baseline are on `main`. M1 not started.
  - B: Biology 2e crawler, parser and exact-hash dedup are on `main`. Parser fixes, M2, L1 and the guideline not started.
  - C: shared LLM client and the Persona generator are on `main`, with 2 trial dialogues (nemotron free). M3 and L2 not started.
  - D: `convert_for_metrics.py` and the metrics setup are on `main` (`part D week 1`). M4 not started.
- Decisions (proposed, to be confirmed by the group):
  - Group number is 03, sample ids are `g03_<A|B|C|D>_0001`.
  - OpenStax books (and Biology 2e) are dropped as a source for LLM generation: their preface forbids ingesting the text into LLMs. Each member picks one book that has no AI restriction in its own preface, license or copyright page. Shortlist (all checked by script): Information Systems for Business and Beyond, Telecommunications and Networking, Database Design 2nd ed., Computer Systems Security. Two members may share one book only if they split it by chapters.
  - 1 sample = 1 QA pair. Labels use the 7 yes/no questions of Table 12 of the paper, one 0/1 value per criterion per QA pair.
  - Work in parallel: methods (part 2-3) run on the paper data and do not wait for the book choice.
- Blockers / questions for the lecturer:
  - May two members share one book, each taking different chapters?
  - If a book has no chapter introduction, summary or key terms, may these fields be left empty, or generated by an LLM from other sections of the chapter?
  - How should the paper's own OpenStax books be handled, given the AI clause?
- Action items (due dates are proposals, counted from 2026-12-15; everyone pushes to their own branch and opens a pull request into `main`):
  | Owner | Task | Due |
  |---|---|---|
  | All | Choose one book, read its preface / copyright page, and write the source, license and "no AI clause" quote into the sample `source` field | 2026-12-17 |
  | All | Push current work to your own branch (`feat/<topic>-<letter>`); never commit keys or `llm_calls.csv` | 2026-12-17 |
  | A | Decide how to handle the 143 bad questions (139 "Teacher:" turns + 4 non-questions): drop those dialogues or turns, regenerate the split and the M0 scores | 2026-12-18 |
  | A | M1 (TF-IDF / BM25) on dev; add torch, transformers and the missing pins to `requirements.txt`; add a quick-start to the README | 2026-12-20 |
  | B | Fix the parser: chapter introduction / summary / key terms must come from the chapter, not from the section itself (`openstax_parser.py`, lines 132-133); write an EPUB parser for the chosen books | 2026-12-19 |
  | B | Near-duplicate dedup (MinHash, similarity >= 0.8) across members and against the 4 paper books; robots.txt must fail closed; read the license from the book, not hard-coded | 2026-12-20 |
  | B | Stop generating from Biology 2e; draft `docs/annotation_guideline.md` from Table 12; M2 and L1 | 2026-12-22 |
  | C | In `generate_dialogs.py`, reject and retry a student turn that starts with "Teacher:" or is not a question; generate and check 5 dialogues per member book (pilot) | 2026-12-19 |
  | C | LLM labeling script (2 models from different families) and the kappa script; M3 and L2 | 2026-12-23 |
  | C | Decide what to do with the stale local branch `dev-indi` (superseded by `main`) | 2026-12-17 |
  | D | Add `encoding="utf-8"` to the `metrics/` scripts; let the converter read `generated_dataset/*.jsonl`; document the separate metrics venv | 2026-12-18 |
  | D | Explain QFactScore 0.997 vs 0.75 in the paper (Appendix C.4), install QuestEval and run it; M4 | 2026-12-23 |
  | D | Send the questions above to the lecturer and record the answers here | 2026-12-17 |
  | All | Decide: one API key per member, or one shared 10 USD top-up (about 2.5 USD each); generate about 10-15% more dialogues than needed to cover duplicates and invalid outputs | 2026-12-17 |
- Next meeting: to be set by the group.

## Contribution log (running)
| Date | Member | What was done | Evidence (PR / commit / file) |
|---|---|---|---|
