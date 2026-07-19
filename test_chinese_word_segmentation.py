"""Unit tests for the coursework BMES HMM segmenter."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from chinese_word_segmentation import (
    BMESHMM,
    CorpusFormatError,
    boundary_set,
    evaluate,
    read_segmented_corpus,
    words_to_tags,
)


class SegmenterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = BMESHMM()
        self.model.train(
            [
                ["我", "爱", "中文", "。"],
                ["中文", "分词", "很", "重要", "。"],
                ["未知", "字符", "也", "能", "处理", "。"],
                ["南京市", "长江大桥", "风景", "很好", "。"],
            ]
        )

    def test_bmes_conversion_for_single_and_multi_character_words(self) -> None:
        characters, tags = words_to_tags(["我", "喜欢", "自然语言"])
        self.assertEqual("".join(characters), "我喜欢自然语言")
        self.assertEqual(tags, ["S", "B", "E", "B", "M", "M", "E"])

    def test_empty_input(self) -> None:
        self.assertEqual(self.model.segment(""), [])

    def test_punctuation_and_character_preservation(self) -> None:
        text = "我爱中文。"
        words = self.model.segment(text)
        self.assertEqual("".join(words), text)
        self.assertEqual(words[-1], "。")

    def test_unseen_character_is_processed(self) -> None:
        text = "我爱𠮷祥"
        self.assertEqual("".join(self.model.segment(text)), text)

    def test_manual_boundary_metric(self) -> None:
        # Gold: AB / C / DE -> {2, 3}; prediction: A / BC / DE -> {1, 3}.
        self.assertEqual(boundary_set(["AB", "C", "DE"]), {2, 3})
        self.assertEqual(boundary_set(["A", "BC", "DE"]), {1, 3})

        class FixedModel:
            @staticmethod
            def segment(_text: str) -> list[str]:
                return ["A", "BC", "DE"]

        metrics, _ = evaluate(FixedModel(), [["AB", "C", "DE"]])  # type: ignore[arg-type]
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["f1"], 0.5)
        self.assertEqual(metrics["exact_sentence_accuracy"], 0.0)

    def test_full_width_space_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "bad.txt"
            path.write_text("中文\u3000分词\n", encoding="utf-8")
            with self.assertRaises(CorpusFormatError):
                read_segmented_corpus(path)

    def test_empty_training_data_is_rejected(self) -> None:
        with self.assertRaises(CorpusFormatError):
            BMESHMM().train([])


if __name__ == "__main__":
    unittest.main()
