"""Module 2 - Feature extraction: N-grams and TF-IDF vectors.

Project : Text Similarity & Plagiarism Detector (NLP course, 2026/2027)
Team    : Huda Jamal Hasan Hammad (202310723)
          Jinan Amjad Asad (202310582)
          Orob Ghanem (202310588)
Part by : Jinan Amjad Asad (202310582)
"""

from nltk.util import ngrams
from sklearn.feature_extraction.text import TfidfVectorizer


def get_ngrams(stems, n):
    """Return the list of N-grams; k stems give k - n + 1 N-grams.

    >>> get_ngrams(["student", "read", "book"], 2)
    [('student', 'read'), ('read', 'book')]
    """
    return list(ngrams(stems, n))


def extract_ngrams(stems):
    """Return the unigrams, bigrams and trigrams of one document."""
    return {
        "unigrams": get_ngrams(stems, 1),
        "bigrams": get_ngrams(stems, 2),
        "trigrams": get_ngrams(stems, 3),
    }


def build_tfidf(stems_a, stems_b):
    """Build the TF-IDF vectors of two documents with one vocabulary.

    Returns:
        (matrix, vectorizer): row 0 of the matrix is document A and
        row 1 is document B.
    """
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    matrix = vectorizer.fit_transform([" ".join(stems_a), " ".join(stems_b)])
    return matrix, vectorizer
