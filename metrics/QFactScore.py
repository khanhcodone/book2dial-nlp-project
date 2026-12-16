"""QFactScore metric. Maintainer: Long (work item D)."""
import json
import argparse
import csv
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from sklearn.metrics.pairwise import cosine_similarity

embed_model = None
qa_model = None
ALPHA = 1
BETA = 1

def compute_similarity(question, answer):
    embeddings = embed_model.encode([question, answer])
    similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    return similarity


def QFactScore_new(question, answer, context):
    if not question or not answer or answer.upper() == 'CANNOTANSWER':
        return 0
    if not question.endswith('?'):
        return 0

    model_answer = qa_model(question=question, context=context)["answer"]
    context_alignment = compute_similarity(answer.lower(), model_answer.lower() )

    # Step 2: Answer Relevance
    answer_relevance = compute_similarity(question.lower(), answer.lower())
    # Final CAA score
    return ALPHA * context_alignment + BETA * answer_relevance


def score_pairs_in_batches(pairs, qa_batch_size=16, embedding_batch_size=64):
    """Score (question, answer, context) triples in batches without changing the formula."""
    scores = [0.0] * len(pairs)
    valid_indices = [
        index for index, (question, answer, _) in enumerate(pairs)
        if question and answer and answer.upper() != "CANNOTANSWER" and question.endswith("?")
    ]
    if not valid_indices:
        return scores

    questions = [pairs[index][0] for index in valid_indices]
    contexts = [pairs[index][2] for index in valid_indices]
    qa_outputs = qa_model(question=questions, context=contexts, batch_size=qa_batch_size)

    embedding_texts = []
    for index, qa_output in zip(valid_indices, qa_outputs):
        question, answer, _ = pairs[index]
        embedding_texts.extend((answer.lower(), qa_output["answer"].lower(), question.lower()))
    embeddings = embed_model.encode(
        embedding_texts, batch_size=embedding_batch_size,
        convert_to_numpy=True, show_progress_bar=False,
    )
    similarities = cosine_similarity(embeddings)

    for valid_position, index in enumerate(valid_indices):
        answer_index = valid_position * 3
        model_answer_index = answer_index + 1
        question_index = answer_index + 2
        context_alignment = similarities[answer_index, model_answer_index]
        answer_relevance = similarities[question_index, answer_index]
        scores[index] = ALPHA * context_alignment + BETA * answer_relevance
    return scores

def process_jsonl(file_path, output_path, device):
    global embed_model, qa_model
    device_name = "cuda:0" if device == "gpu" else "cpu"
    embed_model = SentenceTransformer('msmarco-distilbert-cos-v5', device=device_name)
    qa_model = pipeline('question-answering', model='distilbert-base-cased-distilled-squad',
                        device=0 if device == "gpu" else -1)

    with open(file_path, 'r', encoding='utf-8') as file:
        dialogues = [json.loads(line) for line in file if line.strip()]

    dialogue_pairs = []
    all_pairs = []
    for row in dialogues:
        dialogue = row["dialogue"]
        if len(dialogue) % 2:
            raise ValueError("Dialogue has an unmatched question or answer")
        pairs = [
            (dialogue[index], dialogue[index + 1], row["context"])
            for index in range(0, len(dialogue), 2)
        ]
        dialogue_pairs.append(pairs)
        all_pairs.extend(pairs)

    pair_scores = score_pairs_in_batches(all_pairs)
    score_offset = 0
    with open(output_path, 'w', newline='', encoding='utf-8') as output_file:
        csv_writer = csv.writer(output_file)
        csv_writer.writerow(['QFactScore:'])  # Writing header
        for pairs in dialogue_pairs:
            scores = pair_scores[score_offset:score_offset + len(pairs)]
            score_offset += len(pairs)
            average_score = sum(scores) / len(scores) if scores else 0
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
