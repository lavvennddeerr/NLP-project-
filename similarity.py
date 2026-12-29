"""Module 3 - Similarity: cosine, Jaccard, overall score and passages.

Project : Text Similarity & Plagiarism Detector (NLP course, 2026/2027)
Team    : Huda Jamal Hasan Hammad (202310723)
          Jinan Amjad Asad (202310582)
          Orob Ghanem (202310588)
Part by : Jinan Amjad Asad (202310582)
"""

from sklearn.metrics.pairwise import cosine_similarity

from features import build_tfidf, extract_ngrams

HIGH_LIMIT = 70
MEDIUM_LIMIT = 40
MIN_PASSAGE_WORDS = 5


def cosine_score(matrix):
    """Return the cosine similarity of row 0 and row 1 (from 0 to 1)."""
    value = float(cosine_similarity(matrix[0], matrix[1])[0][0])
    return min(1.0, max(0.0, value))


def jaccard_score(trigrams_a, trigrams_b):
    """Return shared trigrams divided by all different trigrams.

    >>> jaccard_score(["t1", "t2", "t3", "t4"], ["t2", "t3", "t4", "t5"])
    0.6
    """
    set_a, set_b = set(trigrams_a), set(trigrams_b)
    union = set_a | set_b
    return len(set_a & set_b) / len(union) if union else 0.0


def overall_score(cosine, jaccard):
    """Return the overall score as a percentage with one decimal."""
    return round((0.5 * cosine + 0.5 * jaccard) * 100, 1)


def get_verdict(score):
    """Turn a score into High, Medium or Low."""
    if score >= HIGH_LIMIT:
        return "High"
    if score >= MEDIUM_LIMIT:
        return "Medium"
    return "Low"


def _word_ranges(doc, stem_indexes):
    """Join neighbouring stems into (start, end) ranges of the text."""
    ranges = []
    previous = None
    for index in sorted(stem_indexes):
        start, end = doc.spans[index]
        if previous is not None and index == previous + 1:
            ranges[-1] = (ranges[-1][0], end)
        else:
            ranges.append((start, end))
        previous = index
    return ranges


def _sentences_of(doc, ranges):
    """Return the original sentences that touch the given ranges."""
    return [
        " ".join(doc.text[start:end].split())
        for start, end in doc.sentences
        if any(left < end and right > start for left, right in ranges)
    ]


def find_passages(doc_a, doc_b, trigrams_a, trigrams_b):
    """Find the passages of at least five words found in both documents.

    Shared trigrams that follow each other in document A are joined into
    one passage. Words are counted after stopword removal.

    Returns:
        A list of dictionaries with the passage text, its length, its
        ranges in A and B, and the original sentences in A and B.
    """
    places_b = {}
    for index, trigram in enumerate(trigrams_b):
        places_b.setdefault(trigram, []).append(index)

    # Runs of neighbouring shared trigrams, as (first, last) positions.
    runs = []
    for index, trigram in enumerate(trigrams_a):
        if trigram not in places_b:
            continue
        if runs and runs[-1][1] == index - 1:
            runs[-1][1] = index
        else:
            runs.append([index, index])

    passages = []
    for first, last in runs:
        length = last - first + 3
        if length < MIN_PASSAGE_WORDS:
            continue
        indexes_b = set()
        for trigram in trigrams_a[first:last + 1]:
            for place in places_b[trigram]:
                indexes_b.update((place, place + 1, place + 2))
        ranges_a = _word_ranges(doc_a, range(first, last + 3))
        ranges_b = _word_ranges(doc_b, indexes_b)
        start, end = ranges_a[0]
        passages.append({
            "text": " ".join(doc_a.text[start:end].split()),
            "length": length,
            "ranges_a": ranges_a,
            "ranges_b": ranges_b,
            "sentences_a": _sentences_of(doc_a, ranges_a),
            "sentences_b": _sentences_of(doc_b, ranges_b),
        })
    return passages


def compare_documents(doc_a, doc_b):
    """Compare two Document objects and return all the results."""
    ngrams_a = extract_ngrams(doc_a.stems)
    ngrams_b = extract_ngrams(doc_b.stems)
    trigrams_a, trigrams_b = ngrams_a["trigrams"], ngrams_b["trigrams"]
    if not trigrams_a or not trigrams_b:
        raise ValueError(
            "Each document needs at least 3 words after stopword removal."
        )
    matrix, _ = build_tfidf(doc_a.stems, doc_b.stems)
    cosine = cosine_score(matrix)
    jaccard = jaccard_score(trigrams_a, trigrams_b)
    score = overall_score(cosine, jaccard)
    return {
        "doc_a": doc_a,
        "doc_b": doc_b,
        "ngrams_a": ngrams_a,
        "ngrams_b": ngrams_b,
        "matrix_shape": matrix.shape,
        "cosine": cosine,
        "jaccard": jaccard,
        "score": score,
        "verdict": get_verdict(score),
        "passages": find_passages(doc_a, doc_b, trigrams_a, trigrams_b),
    }
