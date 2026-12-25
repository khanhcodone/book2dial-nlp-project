# Annotation guideline

Status: **updated after the first pilot round (2026-12-20)**. Hard cases 4 to 10 and the Coherence test were worked out by
the two pilot annotators from their disagreements. Hard cases 1 to 3 were approved in the review of pull request 3. The
rules have not been tested on new dialogues yet (see section 5).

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
| Answer Relevance | The answer is about what was asked | it is about what was asked, even if it is incomplete | it mainly talks about something else, or gives no answer |
| Informativeness | The answer brings something new to the dialogue | it has at least one fact that no earlier answer gave | it only rewords earlier answers |
| Groundedness | The answer uses textbook content | you can point to a detail of the context, or of an earlier turn, in the answer | it is general talk without such a detail |
| Coherence | The question continues the conversation | it asks further about a point that the answer **just before** it made, or asks for details of that point (see the test below) | it moves to another point, even if the topic is the same or an older answer mentioned it |
| Factual Consistency | The answer is correct according to the context | every fact in it is stated in the context or follows directly from it; combining several facts of the context is fine | a fact, or a link between facts, is wrong or is not in the context |
| Answerability | The textbook can answer the question | the context gives at least one reason, step or detail that answers the main part of the question | the context does not answer it, or only states what the question already assumes (hard cases 7 and 8), whatever the teacher says |
| Specificity | The question is specific, not generic | it names a concept, event or relation of this topic | it could be asked about any text, e.g. "What are the main points?" |

Informativeness of the **first pair**: there is no earlier answer, so give `1` when the answer contains a fact, and `0`
when it contains none.

### Test for Coherence
1. Find the main points that the answer **just before** the question makes.
2. Does the question go deeper into one of them? It may ask what it means, why, how, for an example or for details.
   - Yes: give `1`, also when the detail itself (e.g. the use of land) was not named in that answer.
   - No: give `0`, even if the two points are related.
- A word that belongs to the whole subsection (backup, security, data) is not a link by itself.
- If you still cannot decide, give `0`, because the question in Table 12 says "directly".
- Do not give `0` because the question repeats something. Repetition in the answer is judged in Informativeness.

Where this comes from: the paper gives its annotators only the question in Table 12 and asks for "their judgement"
(Appendix F). The test is **our own addition**, so state this in the report. It follows Appendix G.4, where good follow-up
means that later pairs "delve deeper into that same knowledge". Dialogues that stay on one topic but "often shift to other
related aspects" are described there as lacking follow-up.

### When you are not sure
1. Look for proof in the context. For Groundedness, Factual Consistency and Answerability, if you cannot point to the
   sentence, give `0`.
2. Judge each criterion separately. A weak answer can still belong to a good question. The only link between
   criteria is rule 3 above.
3. A different wording is fine. Judge the content, not the style or the length.
4. Do not use your own knowledge, even when you know that the answer is true.
5. Always choose `0` or `1`. Write the pair down for section 4 if it took long to decide.

## 3. Examples
The ids refer to `data/group/C/pilot_sheet.md`, which has the context and all pairs. P3 means pair 3.

| Criterion | Example with label 1 | Example with label 0 | Why |
|---|---|---|---|
| Answer Relevance | pilot_04 P3: "How often should an organization perform regular backups ...?" | pilot_02 P2: "This is not explained here." | The first answer says how to set the frequency. The second gives no answer. |
| Informativeness | pilot_05 P3: long and repetitive, but new details (forced labor, child labor) | pilot_03 P6: GDPR and data transfers again | The second only combines facts from the answers of P1 and P2. |
| Groundedness | pilot_04 P3: critical data daily, less critical data weekly | pilot_02 P2: "This is not explained here." | The first uses details of the context, the second uses none. |
| Coherence | pilot_06 P2: asks how e-commerce uses the Internet and the Web, which P1 has just explained | pilot_02 P6: asks about USB drives after an answer about public Wi-Fi | The second goes to the next item of a list. |
| Factual Consistency | pilot_04 P3: both facts are in the context | pilot_06 P1: says that *the Internet* is an experimental network | In the context, ARPA Net is the experimental network. One wrong fact is enough for `0`. |
| Answerability | pilot_06 P5: how the cables led to globalization | pilot_05 P3: asks for *examples* of poor working conditions | The context gives a step (the world became "wired"). It names poor working conditions, but gives no example. |
| Specificity | pilot_05 P1: implications for business in relation to animal rights | no case in the pilot; from Table 12: "What is interesting about this passage?" | The first names a topic of the text. A chapter number in the question does not make it generic. |

## 4. Hard cases
Write down each case on which the annotators disagreed in the pilot, and the rule that was agreed.

| # | Case | Rule |
|---|---|---|
| 1 | The answer only says that the topic is not explained | The student gets no answer, so Answer Relevance, Informativeness, Groundedness and Factual Consistency are `0`. Judge Answerability from the context, not from the answer: `1` if the context does contain the answer. Score Coherence and Specificity from the question as usual. |
| 2 | The answer is true but adds a fact, cause or example that is not in the context | Factual Consistency is `0`. Groundedness stays `1` if the answer also uses a detail of the context. An answer that only combines facts of the context stays `1` (pilot_01 P3: an example built from the sales information, the decision and the resulting knowledge). It is `0` if it adds a cause or link that the context does not state (pilot_03 P6). |
| 3 | The answer repeats an earlier answer and adds one small detail | Informativeness is `1` if the detail is a new fact, and `0` if it is only a new wording. |
| 4 | The question is on a related point. Does it go deeper, or does it move on? | `1` if it asks for more about a point that the previous answer made. pilot_06 P2: the Internet and the Web, which that answer has just explained. pilot_05 P6: that answer says that consumer choices could transform agribusiness, and the question asks for one specific change (the use of land). `0` if it moves to another part of the topic. pilot_04 P2: from offsite storage to testing the restoration. pilot_04 P3: from testing the restoration to how often to back up; only the word "backup" is shared. |
| 5 | The questions go through a list, e.g. GDPR, HIPAA, COPPA, FERPA (pilot_03 P3 to P5) | Coherence is `0`. The topic is the same, but no question follows from the answer before it. |
| 6 | The previous answer is "This is not explained here." and the student asks about something else (pilot_02 P3) | Coherence is `0`. |
| 7 | The question asks about a link between two things, but the context only talks about each of them (pilot_05 P2: corruption "in relation to animal rights") | Answerability is `0`, and so is Factual Consistency. The context must state the link itself. Here corruption is mentioned for the people who work in the food chain, not for animals. Compare pilot_05 P5, which is `1`: the context does link consumer choices to changes in agribusiness. |
| 8 | The question asks "how" or "what risks", but the context only states that it is so | Answerability is `0`, and so is Factual Consistency. Examples: pilot_02 P6 (the context says that unknown USB drives "could also put you at risk", but names no risk) and pilot_03 P6 (it says that privacy rights come before business, but not how this is ensured). One reason or step is enough for `1`: pilot_06 P5 (the cables made the world "wired", which brought globalization). |
| 9 | The question asks for measures, but the context only says that the problem must be solved (pilot_05 P4: measures against corruption) | Same as case 8: Answerability and Factual Consistency are `0`. The answer presents labeling rules as a measure against corruption, which the context does not say. |
| 10 | The answer is right in general, but gives a detail to the wrong thing (pilot_06 P1: "experimental network" is said of the Internet instead of ARPA Net) | Factual Consistency is `0`. Answer Relevance, Groundedness and Answerability are not affected. |

## 5. Procedure
1. Pilot: 30 pairs (5 dialogues), scored independently by two people. Mix in one or two dialogues of the paper's
   released data (`generated_dataset/`). Shuffle them and do not tell the annotators which dialogues are whose.
   Discuss the disagreements, then update sections 3 and 4.
   After a change of the rules, two people score about 5 **new** dialogues independently and compute kappa again. Do not
   reuse the pilot pairs for this, because sections 3 and 4 give their labels away. Report both rounds.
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
| `data/group/<owner>/review_sheet.csv` | the scores of the person who decided and checked the LLM labels |
| `data/group/<owner>/review_report.csv` | agreement of the two LLMs and the result of the 20% check |
| `data/group/<owner>/pilot_by_<scorer>.jsonl` | pilot labels of one person |
| `data/group/<owner>/crosscheck_by_<scorer>.jsonl` | cross-check labels of one person |
| `data/group/<owner>/annotation_log.csv` | time spent, for the statistics in part 4.3 |

- One line of a pilot or cross-check file is one dialogue: `{"id": ..., "annotator": ..., "date": ..., "labels": [...]}`.
  `id` is the dialogue id in `dialogues.jsonl` (for a dialogue of the paper, its `uid`), and `labels` has the same
  format as in section 2. Do not copy these labels into `dialogues.jsonl`.
- The labels of the first pilot round are in `data/group/C/pilot_by_Khanh.jsonl` and `pilot_by_Chuan.jsonl`. Chuan scored
  alone. Khanh started from the draft of an LLM (Claude), then checked and approved every label. The ids are those of
  `pilot_sheet.md`: `pilot_01` to `pilot_04` and `pilot_06` are `g03_C_0002`, `0004`, `0005`, `0003` and `0001`, and
  `pilot_05` is a dialogue of the paper. To compute kappa again:
  `python -m src.annotate.kappa --files data/group/C/pilot_by_Khanh.jsonl data/group/C/pilot_by_Chuan.jsonl`
- The log has one row per session, with the columns `date,annotator,step,n_pairs,minutes`. `step` is `pilot`,
  `check` (deciding and checking LLM labels) or `crosscheck`.
