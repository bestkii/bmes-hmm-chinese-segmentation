#!/usr/bin/env python3
"""Chinese word segmentation with a from-scratch BMES Hidden Markov Model.

The training and test files use one segmented sentence per line, with spaces
between gold-standard words. The implementation intentionally uses only the
Python standard library so that the experiment is easy to reproduce.
"""

from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence


STATES = ("B", "M", "E", "S")
LEGAL_STARTS = ("B", "S")
LEGAL_ENDS = ("E", "S")
LEGAL_TRANSITIONS = {
    "B": ("M", "E"),
    "M": ("M", "E"),
    "E": ("B", "S"),
    "S": ("B", "S"),
}


class CorpusFormatError(ValueError):
    """Raised when a segmented corpus cannot be interpreted safely."""


def words_to_tags(words: Sequence[str]) -> tuple[list[str], list[str]]:
    """Convert segmented words into a character sequence and BMES tags."""
    characters: list[str] = []
    tags: list[str] = []
    for word in words:
        if not word:
            raise CorpusFormatError("A corpus sentence contains an empty word.")
        characters.extend(word)
        if len(word) == 1:
            tags.append("S")
        elif len(word) == 2:
            tags.extend(("B", "E"))
        else:
            tags.extend(("B", *("M" for _ in range(len(word) - 2)), "E"))
    return characters, tags


def read_segmented_corpus(path: Path) -> list[list[str]]:
    """Read a UTF-8 corpus containing one whitespace-segmented sentence per line."""
    if not path.exists():
        raise FileNotFoundError(f"Corpus file not found: {path}")

    sentences: list[list[str]] = []
    with path.open("r", encoding="utf-8") as corpus_file:
        for line_number, raw_line in enumerate(corpus_file, start=1):
            if "\x00" in raw_line:
                raise CorpusFormatError(
                    f"{path}, line {line_number}: a NUL character is not valid text."
                )
            if "\u3000" in raw_line:
                raise CorpusFormatError(
                    f"{path}, line {line_number}: replace full-width spaces "
                    "with ordinary spaces between words."
                )
            stripped = raw_line.strip()
            if not stripped:
                continue
            words = stripped.split()
            if not words:
                raise CorpusFormatError(
                    f"{path}, line {line_number}: no words were found."
                )
            sentences.append(words)

    if not sentences:
        raise CorpusFormatError(f"Corpus contains no usable sentences: {path}")
    return sentences


class BMESHMM:
    """A first-order HMM for Chinese word segmentation."""

    def __init__(self, smoothing: float = 0.1) -> None:
        if smoothing <= 0:
            raise ValueError("The smoothing value must be greater than zero.")
        self.smoothing = smoothing
        self.vocabulary: set[str] = set()
        self.start_log_probability: dict[str, float] = {}
        self.transition_log_probability: dict[str, dict[str, float]] = {}
        self.emission_log_probability: dict[str, dict[str, float]] = {}
        self.unknown_log_probability: dict[str, float] = {}
        self.trained = False

    def train(self, segmented_sentences: Iterable[Sequence[str]]) -> None:
        """Estimate HMM probabilities with additive smoothing."""
        start_counts: Counter[str] = Counter()
        transition_counts: dict[str, Counter[str]] = defaultdict(Counter)
        emission_counts: dict[str, Counter[str]] = defaultdict(Counter)
        state_counts: Counter[str] = Counter()
        sentence_count = 0

        for words in segmented_sentences:
            characters, tags = words_to_tags(words)
            if not characters:
                continue
            sentence_count += 1
            start_counts[tags[0]] += 1
            self.vocabulary.update(characters)

            for character, tag in zip(characters, tags):
                emission_counts[tag][character] += 1
                state_counts[tag] += 1
            for previous, current in zip(tags, tags[1:]):
                if current not in LEGAL_TRANSITIONS[previous]:
                    raise CorpusFormatError(
                        f"Illegal BMES transition generated: {previous}->{current}"
                    )
                transition_counts[previous][current] += 1

        if sentence_count == 0:
            raise CorpusFormatError("Training data contains no usable sentences.")

        start_denominator = sentence_count + self.smoothing * len(LEGAL_STARTS)
        self.start_log_probability = {
            state: math.log(
                (start_counts[state] + self.smoothing) / start_denominator
            )
            for state in LEGAL_STARTS
        }

        self.transition_log_probability = {}
        for previous in STATES:
            legal_next = LEGAL_TRANSITIONS[previous]
            denominator = (
                sum(transition_counts[previous][state] for state in legal_next)
                + self.smoothing * len(legal_next)
            )
            self.transition_log_probability[previous] = {
                state: math.log(
                    (transition_counts[previous][state] + self.smoothing)
                    / denominator
                )
                for state in legal_next
            }

        vocabulary_size_with_unknown = len(self.vocabulary) + 1
        self.emission_log_probability = {}
        self.unknown_log_probability = {}
        for state in STATES:
            denominator = (
                state_counts[state] + self.smoothing * vocabulary_size_with_unknown
            )
            self.emission_log_probability[state] = {
                character: math.log((count + self.smoothing) / denominator)
                for character, count in emission_counts[state].items()
            }
            self.unknown_log_probability[state] = math.log(
                self.smoothing / denominator
            )

        self.trained = True

    def _emission_score(self, state: str, character: str) -> float:
        return self.emission_log_probability[state].get(
            character, self.unknown_log_probability[state]
        )

    def decode_tags(self, text: str) -> list[str]:
        """Find the highest-probability legal BMES tag sequence with Viterbi."""
        if not self.trained:
            raise RuntimeError("The model must be trained before decoding.")
        if not text:
            return []

        scores: list[dict[str, float]] = [{} for _ in text]
        backpointers: list[dict[str, str]] = [{} for _ in text]

        for state in LEGAL_STARTS:
            scores[0][state] = (
                self.start_log_probability[state]
                + self._emission_score(state, text[0])
            )

        for position in range(1, len(text)):
            for current in STATES:
                candidates: list[tuple[float, str]] = []
                for previous, previous_score in scores[position - 1].items():
                    if current not in LEGAL_TRANSITIONS[previous]:
                        continue
                    candidate = (
                        previous_score
                        + self.transition_log_probability[previous][current]
                        + self._emission_score(current, text[position])
                    )
                    candidates.append((candidate, previous))
                if candidates:
                    best_score, best_previous = max(
                        candidates, key=lambda item: (item[0], item[1])
                    )
                    scores[position][current] = best_score
                    backpointers[position][current] = best_previous

        possible_ends = [
            (scores[-1][state], state)
            for state in LEGAL_ENDS
            if state in scores[-1]
        ]
        if not possible_ends:
            return ["S"] * len(text)

        _, final_state = max(possible_ends, key=lambda item: (item[0], item[1]))
        tags = [final_state]
        for position in range(len(text) - 1, 0, -1):
            tags.append(backpointers[position][tags[-1]])
        tags.reverse()
        return tags

    def segment(self, text: str) -> list[str]:
        """Segment unspaced text into a list of words."""
        if not text:
            return []
        tags = self.decode_tags(text)
        words: list[str] = []
        current_word = ""

        for character, tag in zip(text, tags):
            if tag == "S":
                if current_word:
                    words.append(current_word)
                    current_word = ""
                words.append(character)
            elif tag == "B":
                if current_word:
                    words.append(current_word)
                current_word = character
            elif tag == "M":
                current_word += character
            elif tag == "E":
                current_word += character
                words.append(current_word)
                current_word = ""

        if current_word:
            words.append(current_word)
        if "".join(words) != text:
            raise RuntimeError("Segmentation failed to preserve the input characters.")
        return words


def boundary_set(words: Sequence[str]) -> set[int]:
    """Return internal word-boundary offsets for a segmented sentence."""
    boundaries: set[int] = set()
    offset = 0
    for word in words[:-1]:
        offset += len(word)
        boundaries.add(offset)
    return boundaries


def evaluate(
    model: BMESHMM, gold_sentences: Iterable[Sequence[str]]
) -> tuple[dict[str, float], list[tuple[list[str], list[str]]]]:
    """Evaluate boundary precision/recall/F1 and exact-sentence accuracy."""
    true_positive = 0
    predicted_total = 0
    gold_total = 0
    exact_matches = 0
    sentence_count = 0
    examples: list[tuple[list[str], list[str]]] = []

    for gold_words in gold_sentences:
        text = "".join(gold_words)
        predicted_words = model.segment(text)
        predicted_boundaries = boundary_set(predicted_words)
        gold_boundaries = boundary_set(gold_words)
        true_positive += len(predicted_boundaries & gold_boundaries)
        predicted_total += len(predicted_boundaries)
        gold_total += len(gold_boundaries)
        exact_matches += int(predicted_words == list(gold_words))
        sentence_count += 1
        examples.append((list(gold_words), predicted_words))

    precision = true_positive / predicted_total if predicted_total else 0.0
    recall = true_positive / gold_total if gold_total else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    accuracy = exact_matches / sentence_count if sentence_count else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_sentence_accuracy": accuracy,
        "sentences": float(sentence_count),
    }, examples


def build_argument_parser() -> argparse.ArgumentParser:
    script_directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Train and evaluate a BMES HMM Chinese word segmenter."
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=script_directory / "data" / "train.txt",
        help="UTF-8 whitespace-segmented training corpus.",
    )
    parser.add_argument(
        "--test",
        type=Path,
        default=script_directory / "data" / "test.txt",
        help="UTF-8 whitespace-segmented test corpus.",
    )
    parser.add_argument(
        "--input",
        default="南京市长江大桥",
        help="Unsegmented Chinese text to process.",
    )
    parser.add_argument(
        "--smoothing",
        type=float,
        default=0.1,
        help="Positive additive-smoothing constant (default: 0.1).",
    )
    parser.add_argument(
        "--examples",
        type=int,
        default=5,
        help="Number of representative test examples to print.",
    )
    return parser


def main() -> int:
    args = build_argument_parser().parse_args()
    try:
        training_sentences = read_segmented_corpus(args.train)
        test_sentences = read_segmented_corpus(args.test)
        model = BMESHMM(smoothing=args.smoothing)
        model.train(training_sentences)
        metrics, examples = evaluate(model, test_sentences)
        segmented_input = model.segment(args.input)
    except (CorpusFormatError, FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"Error: {error}")
        return 1

    print("BMES HMM Chinese Word Segmentation")
    print(f"Training sentences: {len(training_sentences)}")
    print(f"Test sentences: {len(test_sentences)}")
    print(f"Vocabulary size: {len(model.vocabulary)} characters")
    print(f"Input: {args.input}")
    print(f"Segmentation: {' / '.join(segmented_input)}")
    print()
    print("Boundary evaluation")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 score:  {metrics['f1']:.4f}")
    print(
        "Exact sentence accuracy: "
        f"{metrics['exact_sentence_accuracy']:.4f}"
    )
    print()
    print("Representative test results")
    for index, (gold, predicted) in enumerate(
        examples[: max(0, args.examples)], start=1
    ):
        print(f"{index}. Gold:      {' / '.join(gold)}")
        print(f"   Predicted: {' / '.join(predicted)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
