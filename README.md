# Text Similarity & Plagiarism Detector

A Python program that reads two English documents, gives a similarity score
from 0 to 100% and shows the passages that match.

Natural Language Processing course project, 2026/2027, first semester.

## Team

| Name | ID | Part |
|---|---|---|
| Huda Jamal Hasan Hammad | 202310723 | Module 1 (preprocessing), main program, README |
| Jinan Amjad Asad | 202310582 | Modules 2 and 3 (features, similarity), automatic checks |
| Orob Ghanem | 202310588 | Module 4 (report, chart), web interface (bonus) |

## Setup

You need Python 3.8 or newer.

```
python -m venv venv
venv\Scripts\activate           # Windows
source venv/bin/activate        # macOS or Linux
pip install -r requirements.txt
```

The first run downloads the NLTK data (stopwords and tokenizer), so it needs
an internet connection.

## How to run

```
python main.py docA.txt docB.txt                  # .txt, .pdf or .docx
python main.py --text "first text" "second text"  # text typed directly
python main.py --tests                            # the 5 test pairs
python -m unittest discover tests                 # automatic checks
streamlit run app.py                              # web interface (bonus)
```

The results go to the `output/` folder: `report.html` and `chart.png`.
Use `--output FOLDER` to change the folder and `--all-trigrams` to print every
trigram.

## How it works

1. **Preprocessing**: remove HTML tags and symbols, lowercase, tokenize,
   remove stopwords, stem with the Porter stemmer.
2. **Features**: unigrams, bigrams, trigrams and TF-IDF vectors.
3. **Similarity**: `score = (0.5 x cosine + 0.5 x Jaccard) x 100`
4. **Output**: verdict, matched passages, HTML report and bar chart.

| Score | Verdict |
|---|---|
| 70 - 100% | High: likely plagiarism |
| 40 - 69.9% | Medium: check by hand |
| 0 - 39.9% | Low: likely original |

## Test results

| Pair | Cosine | Jaccard | Score | Verdict |
|---|---|---|---|---|
| T1 Identical | 1.000 | 1.000 | 100.0% | High |
| T2 Word forms | 0.948 | 0.874 | 91.1% | High |
| T3 Reordered | 0.926 | 0.669 | 79.8% | High |
| T4 Half copied | 0.488 | 0.330 | 40.9% | Medium |
| T5 Unrelated | 0.004 | 0.000 | 0.2% | Low |

## Files

```
preprocessing.py   Module 1
features.py        Module 2
similarity.py      Module 3
report.py          Module 4
main.py            runs everything
app.py             web interface (bonus)
tests/             the 5 test pairs and the automatic checks
results/           saved results of the 5 test pairs
docs/report.pdf    project report
```
