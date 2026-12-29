"""Module 1 - Text preprocessing: read, clean, tokenize and stem a document.

Project : Text Similarity & Plagiarism Detector (NLP course, 2026/2027)
Team    : Huda Jamal Hasan Hammad (202310723)
          Jinan Amjad Asad (202310582)
          Orob Ghanem (202310588)
Part by : Huda Jamal Hasan Hammad (202310723)
"""

import os
import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import sent_tokenize, word_tokenize

TAG_PATTERN = r"<[^>]+>"
NON_LETTER_PATTERN = r"[^a-zA-Z\s]"
SPACE_PATTERN = r"\s+"

_STEMMER = PorterStemmer()
_STOPWORDS = set()


class Document:
    """A preprocessed document and the links back to its original text.

    Attributes:
        name: name shown in the report.
        text: original text without HTML tags.
        sentences: list of (start, end) positions of each sentence in text.
        stems: list of stems, the main output of Module 1.
        spans: spans[i] is the (start, end) position in text of stems[i].
    """

    def __init__(self, name, text, sentences, stems, spans):
        """Store the results of build_document."""
        self.name = name
        self.text = text
        self.sentences = sentences
        self.stems = stems
        self.spans = spans


def ensure_nltk_data():
    """Download the NLTK data the project needs, only if it is missing."""
    if _STOPWORDS:
        return
    # Newer NLTK versions use "punkt_tab", older ones use "punkt".
    for package in ("stopwords", "punkt_tab", "punkt"):
        folder = "corpora" if package == "stopwords" else "tokenizers"
        try:
            nltk.data.find("{}/{}".format(folder, package))
        except LookupError:
            nltk.download(package, quiet=True)
    try:
        _STOPWORDS.update(stopwords.words("english"))
        sent_tokenize("Test.")
    except LookupError as error:
        raise RuntimeError(
            "NLTK data is missing. Connect to the internet and run: "
            "python -m nltk.downloader stopwords punkt punkt_tab"
        ) from error


def read_document(path):
    """Read a .txt, .pdf or .docx file and return its text."""
    if not os.path.isfile(path):
        raise FileNotFoundError("File not found: {}".format(path))
    extension = os.path.splitext(path)[1].lower()
    if extension == ".txt":
        try:
            with open(path, encoding="utf-8-sig") as file:
                return file.read()
        except UnicodeDecodeError:
            with open(path, encoding="cp1252", errors="replace") as file:
                return file.read()
    if extension == ".pdf":
        from pypdf import PdfReader
        pages = PdfReader(path).pages
        return "\n".join(page.extract_text() or "" for page in pages)
    if extension == ".docx":
        from docx import Document as WordFile
        return "\n".join(par.text for par in WordFile(path).paragraphs)
    raise ValueError("Unsupported file type '{}'. "
                     "Use .txt, .pdf or .docx.".format(extension))


def clean_text(text):
    """Remove HTML tags, then non-letters, then extra spaces."""
    text = re.sub(TAG_PATTERN, " ", text)
    text = re.sub(NON_LETTER_PATTERN, " ", text)
    return re.sub(SPACE_PATTERN, " ", text).strip()


def preprocess(text):
    """Run all the preprocessing steps and return the list of stems.

    >>> preprocess("<p>The Students ARE running to the Library!!</p>")
    ['student', 'run', 'librari']
    """
    ensure_nltk_data()
    words = word_tokenize(clean_text(text).lower())
    words = [word for word in words if word not in _STOPWORDS]
    return [_STEMMER.stem(word) for word in words]


def split_sentences(text):
    """Return the (start, end) position of every sentence in the text.

    Sentences are split before the punctuation is removed, because
    sent_tokenize needs the full stops to know where a sentence ends.
    """
    ensure_nltk_data()
    positions = []
    cursor = 0
    for sentence in sent_tokenize(text):
        start = text.index(sentence, cursor)
        cursor = start + len(sentence)
        positions.append((start, cursor))
    return positions


def build_document(name, raw_text):
    """Preprocess a text and remember where every stem came from.

    The stems are the same as preprocess(raw_text). Working word by word
    also gives the position of each stem, which Module 4 uses to
    highlight the copied passages in the original text.
    """
    # Replace each tag with the same number of spaces to keep positions.
    text = re.sub(TAG_PATTERN, lambda tag: " " * len(tag.group()), raw_text)
    stems = []
    spans = []
    for word in re.finditer(r"[a-zA-Z]+", text):
        for stem in preprocess(word.group()):
            stems.append(stem)
            spans.append(word.span())
    if not stems:
        raise ValueError(
            "'{}' has no English words to compare.".format(name)
        )
    return Document(name, text, split_sentences(text), stems, spans)


def load_document(path):
    """Read a file and return it as a preprocessed Document."""
    return build_document(os.path.basename(path), read_document(path))
