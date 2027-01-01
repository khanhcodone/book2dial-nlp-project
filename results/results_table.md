# Shared results table

One row per method. Each member fills in only their own rows.

- Data: the paper's dataset, split by dialogue (seed 42). Dev = 523 QA pairs, test = 507 QA pairs.
- Metrics come from `python -m src.evaluate`: BLEU (sacrebleu, 0-100), ROUGE-L F1, BERTScore F1 (`roberta-large`).
- BERTScore is reported **with** baseline rescaling (`--rescale`), as the group decided on 2026-12-30. The M0 and M1 rows still show scores without rescaling, so do not compare that column with M3 and L2 until they are updated.
- File names: `results/<id>_<split>_predictions.jsonl` and `results/<id>_<split>_scores.json`, with `<id>` = `m1`, `l2`, ...
- Tune on dev. Run test **once**, when the method is final. Put the best number of each column in bold.
- For methods with a random seed, report mean and standard deviation, and the number of seeds in Notes.

## Dev

| ID | Method | Owner | BLEU | ROUGE-L | BERTScore | Empty predictions | Notes |
|---|---|---|---:|---:|---:|---:|---|
| M0 | Lead-1 (trivial baseline) | A | 0.30 | 0.1232 | 0.8544 | 0 | [scores](m0_dev_scores.json) |
| M1 | TF-IDF / BM25 sentence selection | A |0.41341347871941153 |0.13039734905037675 |0.8476700782775879 | | |
| M2 | Word2Vec + Random Forest sentence ranking | B | | | | | |
| M3 | BiLSTM seq2seq with attention and copying | C | **24.41** ± 2.26 | **0.3907** ± 0.0005 | 0.3932 ± 0.0069 | 0 | mean ± standard deviation of 3 seeds: [42](m3_seed42_dev_rescaled_scores.json), [43](m3_seed43_dev_rescaled_scores.json), [44](m3_seed44_dev_rescaled_scores.json) |
| M4 | FLAN-T5 fine-tuning | D | | | | | |
| L1 | LLM zero-shot | B | | | | | |
| L2 | LLM few-shot, 3 nearest train examples | C | 16.80 | 0.3510 | **0.4009** | 0 | [scores](l2_dev_rescaled_scores.json), [run](l2_dev_run.json) |

## Test (run once)

| ID | Method | Owner | BLEU | ROUGE-L | BERTScore | Empty predictions | Notes |
|---|---|---|---:|---:|---:|---:|---|
| M0 | Lead-1 (trivial baseline) | A | | | | | |
| M1 | TF-IDF / BM25 sentence selection | A | | | | | |
| M2 | Word2Vec + Random Forest sentence ranking | B | | | | | |
| M3 | BiLSTM seq2seq with attention and copying | C | | | | | |
| M4 | FLAN-T5 fine-tuning | D | | | | | |
| L1 | LLM zero-shot | B | | | | | |
| L2 | LLM few-shot, 3 nearest train examples | C | | | | | |

## LLM runs (L1, L2)

| ID | Split | Model and version | Call date | Invalid outputs (%) | USD per 1,000 samples | Seconds per 1,000 samples | Prompt file |
|---|---|---|---|---:|---:|---:|---|
| L1 | | | | | | | |
| L2 | dev | `deepseek/deepseek-v4-flash-0731` on `deepinfra/fp8` | 2026-12-25 | 0.0 | 0.2137 | 2099 | `prompts/teacher_qa_v1/` |

## Numbers from the paper

BLEU of FLAN-T5-Large, from Table 4 of the paper (Wang et al., 2024). The paper tests on **other datasets** and gives no
ROUGE-L or BERTScore in that table, so these rows are for context and must not be ranked against the tables above.

| Setting | CoQA (MCTest) | CoQA (CNN) | NCTE |
|---|---:|---:|---:|
| Zero-shot | 3.96 | 3.67 | 1.08 |
| Fine-tuned on UltraChat first | 25.47 | 14.89 | 8.74 |
| Fine-tuned on Book2Dial Math first | 26.10 | 13.95 | 8.79 |
| Fine-tuned on Book2Dial Business first | 18.91 | 13.29 | **8.99** |
| Fine-tuned on Book2Dial Science first | 22.36 | 14.96 | 8.73 |
| Fine-tuned on Book2Dial Social Science first | **26.30** | **15.11** | 8.37 |
| Fine-tuned on all four Book2Dial domains first | 23.05 | 14.31 | 8.41 |

"First" means: before fine-tuning on the target dataset. Only the zero-shot row has no fine-tuning at all.
