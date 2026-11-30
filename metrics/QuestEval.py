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
    with open(file_path, 'r') as file, open(output_path, 'w', newline='') as output_file:
        csv_writer = csv.writer(output_file)
        csv_writer.writerow(['QuestEval:'])  # Writing header

        for line in file:
            data = json.loads(line)
            context = data['context']
            dialogue = data['dialogue']

            line_score = 0
            num_pairs = 0

            for i in range(0, len(dialogue), 2):
                question = dialogue[i]
                answer = dialogue[i + 1]
                score = questeval.corpus_questeval(hypothesis=[question], sources=[answer])
                line_score += score['corpus_score']
                num_pairs += 1

            average_score = line_score / num_pairs if num_pairs > 0 else 0
            csv_writer.writerow([average_score])  # Writing average score of each line

def main():
    parser = argparse.ArgumentParser(description="Process a JSONL file for QA scoring.")
    parser.add_argument("--file_path", type=str, help="Path to the JSONL file")
    parser.add_argument("--output_path", type=str, help="Path to the output CSV file")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "gpu"], help="Device to use (cpu or gpu)")

    args = parser.parse_args()

    process_jsonl(args.file_path, args.output_path, args.device)

if __name__ == "__main__":
    main()
