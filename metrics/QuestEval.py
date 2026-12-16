"""QuestEval metric. Maintainer: Long (work item D)."""
import json
import argparse
import csv
from questeval.questeval_metric import QuestEval


def patch_t5_generation(questeval):
    """Pass T5's configured start token explicitly for modern Transformers."""
    patched = set()
    for group in questeval.models.values():
        if not isinstance(group, dict):
            continue
        for api_model in group.values():
            model = getattr(api_model, "model", None)
            if model is None or id(model) in patched:
                continue
            patched.add(id(model))
            original_generate = model.generate
            start_token_id = model.config.decoder_start_token_id
            if start_token_id is None:
                start_token_id = api_model.tokenizer.pad_token_id

            def generate_compat(*args, _generate=original_generate,
                                _start_id=start_token_id, **kwargs):
                if kwargs.get("decoder_start_token_id") is None:
                    kwargs["decoder_start_token_id"] = _start_id
                return _generate(*args, **kwargs)

            model.generate = generate_compat


def process_jsonl(file_path, output_path, device):
    if device == 'gpu':
        questeval = QuestEval(no_cuda=False)
    else:
        questeval = QuestEval(no_cuda=True)
    patch_t5_generation(questeval)
    with open(file_path, 'r', encoding='utf-8') as file:
        dialogues = [json.loads(line) for line in file if line.strip()]

    questions, answers, pair_counts = [], [], []
    for row in dialogues:
        dialogue = row['dialogue']
        if len(dialogue) % 2:
            raise ValueError("Dialogue has an unmatched question or answer")
        pair_counts.append(len(dialogue) // 2)
        questions.extend(dialogue[0::2])
        answers.extend(dialogue[1::2])

    pair_scores = []
    if questions:
        pair_scores = questeval.corpus_questeval(
            hypothesis=questions, sources=answers
        )['ex_level_scores']

    with open(output_path, 'w', newline='', encoding='utf-8') as output_file:
        csv_writer = csv.writer(output_file)
        csv_writer.writerow(['QuestEval:'])  # Writing header
        score_offset = 0
        for pair_count in pair_counts:
            scores = pair_scores[score_offset:score_offset + pair_count]
            score_offset += pair_count
            average_score = sum(scores) / len(scores) if scores else 0
            csv_writer.writerow([average_score])  # One average per dialogue

def main():
    parser = argparse.ArgumentParser(description="Process a JSONL file for QA scoring.")
    parser.add_argument("--file_path", type=str, help="Path to the JSONL file")
    parser.add_argument("--output_path", type=str, help="Path to the output CSV file")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "gpu"], help="Device to use (cpu or gpu)")

    args = parser.parse_args()

    process_jsonl(args.file_path, args.output_path, args.device)

if __name__ == "__main__":
    main()
