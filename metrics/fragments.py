"""Extractive fragment coverage and density, using spaCy English tokenization.

This implements the greedy fragment matching described by Grusky et al. and
used by the upstream Newsroom ``Fragments`` class. A blank English pipeline
provides the same spaCy tokenizer without the unrelated Newsroom web app or a
downloaded language model.
"""
import spacy


_TOKENIZER = spacy.blank("en")


def fragment_lengths(summary: str, source: str) -> tuple[list[str], list[int]]:
    summary_tokens = [token.text.lower() for token in _TOKENIZER(summary)]
    source_tokens = [token.text.lower() for token in _TOKENIZER(source)]
    matches: list[int] = []
    summary_start = 0

    while summary_start < len(summary_tokens):
        source_start = 0
        best_length = 0
        while source_start < len(source_tokens):
            if summary_tokens[summary_start] == source_tokens[source_start]:
                summary_end = summary_start
                source_end = source_start
                while (
                    summary_end < len(summary_tokens)
                    and source_end < len(source_tokens)
                    and summary_tokens[summary_end] == source_tokens[source_end]
                ):
                    summary_end += 1
                    source_end += 1
                length = summary_end - summary_start
                if length > best_length:
                    best_length = length
                source_start = source_end
            else:
                source_start += 1

        if best_length:
            matches.append(best_length)
            summary_start += best_length
        else:
            summary_start += 1

    return summary_tokens, matches


def coverage(summary: str, source: str) -> float:
    tokens, matches = fragment_lengths(summary, source)
    return sum(matches) / len(tokens) if tokens else 0.0


def density(summary: str, source: str) -> float:
    tokens, matches = fragment_lengths(summary, source)
    return sum(length * length for length in matches) / len(tokens) if tokens else 0.0
