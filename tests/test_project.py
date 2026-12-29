"""Automatic checks (run: python -m unittest discover tests).

Project : Text Similarity & Plagiarism Detector (NLP course, 2026/2027)
Team    : Huda Jamal Hasan Hammad (202310723)
          Jinan Amjad Asad (202310582)
          Orob Ghanem (202310588)
Part by : Jinan Amjad Asad (202310582)
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features import build_tfidf, get_ngrams  # noqa: E402
from main import TEST_PAIRS, run_test_pairs  # noqa: E402
from preprocessing import build_document, preprocess  # noqa: E402
from similarity import (compare_documents, get_verdict,  # noqa: E402
                        jaccard_score, overall_score)

EXAMPLE = "<p>The Students ARE running to the Library!!</p>"
STEMS = ["student", "read", "book", "librari"]


class ProjectTests(unittest.TestCase):
    """Check the examples given in the project specification."""

    def test_preprocess_example(self):
        """The example of Module 1 gives the expected stems."""
        self.assertEqual(preprocess(EXAMPLE), ["student", "run", "librari"])

    def test_document_has_the_same_stems(self):
        """build_document keeps the same stems as preprocess."""
        text = "<b>Bees cannot stop!</b> They don't rest. 3 cats, Mr. Smith."
        doc = build_document("x", text)
        self.assertEqual(doc.stems, preprocess(text))
        self.assertEqual(len(doc.stems), len(doc.spans))

    def test_ngram_count(self):
        """k stems give k - n + 1 N-grams."""
        for size in (1, 2, 3):
            self.assertEqual(len(get_ngrams(STEMS, size)), 4 - size + 1)

    def test_tfidf_has_two_rows(self):
        """The TF-IDF matrix has one row for each document."""
        matrix, _ = build_tfidf(STEMS, STEMS[:3])
        self.assertEqual(matrix.shape[0], 2)

    def test_jaccard_example(self):
        """The example of Module 3 gives 3 / 5 = 0.60."""
        self.assertAlmostEqual(jaccard_score("abcd", "bcde"), 0.6)

    def test_score_and_limits(self):
        """The score formula and the verdict limits are correct."""
        self.assertEqual(overall_score(1.0, 1.0), 100.0)
        verdicts = [get_verdict(s) for s in (70, 69.9, 40, 39.9)]
        self.assertEqual(verdicts, ["High", "Medium", "Medium", "Low"])

    def test_short_passages_are_ignored(self):
        """Four shared words are not a passage, five words are."""
        five = "Green rivers carry heavy stones"
        for shared, count in ((five, 1), (five.rsplit(" ", 1)[0], 0)):
            doc_a = build_document("a", shared + " yesterday")
            doc_b = build_document("b", "Suddenly " + shared)
            result = compare_documents(doc_a, doc_b)
            self.assertEqual(len(result["passages"]), count)

    def test_five_pairs(self):
        """Every test pair gets its expected verdict."""
        verdicts = [result["verdict"] for result in run_test_pairs()]
        self.assertEqual(verdicts, [pair[2] for pair in TEST_PAIRS])


if __name__ == "__main__":
    unittest.main()
