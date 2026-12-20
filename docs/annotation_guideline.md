# Annotation guideline

Status: **draft for the pilot**. The definitions and rules are ready to be tested. The parts marked "to fill in" are
completed with the 30-pair pilot (task C3), and the rules marked "proposed" are confirmed or changed there.

## 1. What is annotated
- One sample is **one question-answer pair** of a dialogue. Each pair gets seven labels, one per criterion.
- Use only the textbook subsection (`context`) and the earlier turns of the same dialogue. Do not use outside knowledge.
- Read the context first, then score the pairs in order.
- Keep weak pairs and give them the labels they deserve. Do not delete single pairs from a dialogue.

## 2. Labels
Each label is `1` (criterion met) or `0` (not met). The questions are copied from Table 12 of the paper
(Wang et al., 2024, Findings of ACL).

| Key in `labels` | Criterion | Question from Table 12 | yes | no |
|---|---|---|---:|---:|
| `answer_relevance` | Answer Relevance | Is the response directly addressing the posed question? (answer no if it is answering a different question) | 1 | 0 |
| `informativeness` | Informativeness | Does the current answer introduce new information that was not mentioned in previous answers within the same conversation? | 1 | 0 |
| `groundedness` | Groundedness | Does the answer contain specific details or data points mentioned in the contextual background or previous dialogue? | 1 | 0 |
| `coherence` | Coherence | Does the current question directly follow up on the immediate previous answer? (Ignore the first QA pair) | 1 | 0 |
| `factual_consistency` | Factual Consistency | Does the answer correctly address the question, considering the context provided? (If 'answerability' is 'no,' then this criterion should also be 'no.') | 1 | 0 |
| `answerability` | Answerability | Can the question be answered given the context? | 1 | 0 |
| `specificity` | Specificity | Does this question exhibit generality, such that it could be relevant beyond the immediate context provided? (e.g. What is interesting about this passage?) | **0** | **1** |

Three rules to remember:
1. **Specificity is reversed.** The question asks about *generality*, but the criterion is "specific, rather than
   general" (paper, section 3.2.7). A general question gets `0`, a specific question gets `1`.
2. **Coherence of the first pair is `null`**, because there is no previous answer. Leave these pairs out of averages
   and kappa.
3. If `answerability` is `0`, then `factual_consistency` is also `0`.

`labels` is a list with one object per QA pair, in the order of `qas`. See `data/group/example.jsonl`.

### What each criterion means
The meaning follows section 3.2 of the paper. The last two columns are the group's working rules.

| Criterion | Meaning | Give `1` when | Give `0` when |
|---|---|---|---|
| Answer Relevance | The answer is about what was asked | it answers the main part of the question | it answers another question, or gives no answer |
| Informativeness | The answer brings something new to the dialogue | it has at least one fact that no earlier answer gave | it only rewords earlier answers |
| Groundedness | The answer uses textbook content | you can point to a detail of the context, or of an earlier turn, in the answer | it is general talk without such a detail |
| Coherence | The question continues the conversation | it picks up something from the answer **just before** it | it moves to another point, even one from an older answer |
| Factual Consistency | The answer is correct according to the context | every fact in it is stated in the context or follows directly from it | a fact is wrong, or is not in the context |
| Answerability | The textbook can answer the question | the context contains the answer | the context does not contain it, whatever the teacher says |
| Specificity | The question is specific, not generic | it names a concept, event or relation of this topic | it could be asked about any text, e.g. "What are the main points?" |

Informativeness of the **first pair**: there is no earlier answer, so give `1` when the answer contains a fact, and `0`
when it contains none.

### When you are not sure
1. Look for proof in the context. For Groundedness, Factual Consistency and Answerability, if you cannot point to the
   sentence, give `0`.
2. Judge each criterion separately. A weak answer can still belong to a good question. The only link between
   criteria is rule 3 above.
3. A different wording is fine. Judge the content, not the style or the length.
4. Do not use your own knowledge, even when you know that the answer is true.
5. Always choose `0` or `1`. Write the pair down for section 4 if it took long to decide.

## 3. Examples
Take the examples from the pilot, and give the dialogue `id` and the pair number.

| Criterion | Example with label 1 | Example with label 0 | Why |
|---|---|---|---|
| Answer Relevance | to fill in | to fill in | |
| Informativeness | to fill in | to fill in | |
| Groundedness | to fill in | to fill in | |
| Coherence | to fill in | to fill in | |
| Factual Consistency | to fill in | to fill in | |
| Answerability | to fill in | to fill in | |
| Specificity | to fill in | to fill in | |

## 4. Hard cases
Write down each case on which the annotators disagreed in the pilot, and the rule that was agreed.

| # | Case | Rule |
|---|---|---|
| 1 | The answer only says that the topic is not explained | Proposed, to confirm in the pilot: the student gets no answer, so Answer Relevance, Informativeness, Groundedness and Factual Consistency are `0`. Judge Answerability from the context, not from the answer: `1` if the context does contain the answer. Score Coherence and Specificity from the question as usual. |
| 2 | The answer is true but adds a fact, cause or example that is not in the context | Proposed, to confirm in the pilot: Factual Consistency is `0`. Groundedness stays `1` if the answer also uses a detail of the context. |
| 3 | The answer repeats an earlier answer and adds one small detail | Proposed, to confirm in the pilot: Informativeness is `1` if the detail is a new fact, and `0` if it is only a new wording. |

## 5. Procedure
1. Pilot: 30 pairs (5 dialogues), scored independently by two people. Mix in one or two dialogues of the paper's
   released data (`generated_dataset/`). Shuffle them and do not tell the annotators which dialogues are whose.
   Discuss the disagreements, then update sections 3 and 4.
2. Two LLMs from different model families score every pair independently (`llm_labels`). Neither is from the family of
   the model that generated the dialogues.
3. A person decides where the two LLMs disagree and checks at least 20% of the other pairs. The result goes to
   `labels`, and the person's member code to `annotator`.
4. Cross-check at least 50 pairs of another member without looking at the existing labels: A scores B, B scores C,
   C scores D, D scores A. Score whole dialogues (9 dialogues = 54 pairs), because Informativeness and Coherence
   depend on the earlier turns.
5. For each criterion, report Cohen's kappa, the share of pairs with the same label, and the number of pairs. Above
   0.6 is good, above 0.8 is very good. When almost every label is the same (for example Specificity), kappa can be
   low although the annotators agree, so always read both numbers. If kappa cannot be computed, write "n/a".

### Comparing with the paper
- Compare the group data with dialogues of the paper that **the same annotators** scored with this guideline.
  Different people can be more or less strict, so scores from different annotators are not comparable.
- Show the paper's human scores (Table 3) for reference only. They do not decide whether our data is good enough. The
  Persona (High Info) row comes from 4 dialogues: one subsection from each of the 4 textbooks (Appendix F).
- Report the number of dialogues and pairs behind every score.
- Do not change a rule to get higher scores. Change a rule only when the pilot shows that it is unclear, and then score
  the affected pairs again.

### Where the files go
`<owner>` is the member whose data is scored, `<scorer>` is the person who scores it.

| File | Content |
|---|---|
| `data/group/<owner>/dialogues.jsonl` | the final labels, in `labels` and `annotator` |
| `data/group/<owner>/pilot_by_<scorer>.jsonl` | pilot labels of one person |
| `data/group/<owner>/crosscheck_by_<scorer>.jsonl` | cross-check labels of one person |
| `data/group/<owner>/annotation_log.csv` | time spent, for the statistics in part 4.3 |

- One line of a pilot or cross-check file is one dialogue: `{"id": ..., "annotator": ..., "date": ..., "labels": [...]}`.
  `id` is the dialogue id in `dialogues.jsonl` (for a dialogue of the paper, its `uid`), and `labels` has the same
  format as in section 2. Do not copy these labels into `dialogues.jsonl`.
- The log has one row per session, with the columns `date,annotator,step,n_pairs,minutes`. `step` is `pilot`,
  `check` (deciding and checking LLM labels) or `crosscheck`.
