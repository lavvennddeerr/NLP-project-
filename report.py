"""Module 4 - Output: screen summary, HTML report and bar chart.

Project : Text Similarity & Plagiarism Detector (NLP course, 2026/2027)
Team    : Huda Jamal Hasan Hammad (202310723)
          Jinan Amjad Asad (202310582)
          Orob Ghanem (202310588)
Part by : Orob Ghanem (202310588)
"""

import base64
from datetime import datetime
from html import escape

import matplotlib
matplotlib.use("Agg")  # Draw to a file, no window needed.
import matplotlib.pyplot as plt  # noqa: E402

from similarity import HIGH_LIMIT, MEDIUM_LIMIT  # noqa: E402

COLOURS = {"High": "#c0392b", "Medium": "#b9770e", "Low": "#1e8449"}
MEANINGS = {
    "High": "Likely plagiarism",
    "Medium": "Check by hand",
    "Low": "Likely original",
}

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Plagiarism report</title>
<style>
body {{ font-family: Segoe UI, Arial, sans-serif; color: #1c2833;
  max-width: 1000px; margin: 2rem auto; padding: 0 1rem; line-height: 1.6; }}
h1 {{ margin-bottom: 0; }} h2 {{ margin-top: 2rem; }}
.muted {{ color: #566573; }}
.score {{ font-size: 3rem; font-weight: 700; color: {colour}; }}
.verdict {{ background: {colour}; color: white; border-radius: 6px;
  padding: .3rem .8rem; font-weight: 600; }}
table {{ border-collapse: collapse; }}
td, th {{ border: 1px solid #ccd1d1; padding: .45rem .9rem;
  text-align: left; vertical-align: top; }}
.columns {{ display: grid; gap: 1rem;
  grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); }}
.box {{ border: 1px solid #ccd1d1; border-radius: 8px; padding: 1rem;
  overflow-wrap: anywhere; }}
.text {{ white-space: pre-wrap; }}
mark {{ background: #ffe08a; }}
img {{ max-width: 100%; }}
</style></head><body>
<h1>Plagiarism report</h1>
<p class="muted">{name_a} vs {name_b} &middot; {date}</p>
<p><span class="score">{score:.1f}%</span>
<span class="verdict">{verdict}</span> {meaning}</p>
<table><tr><th>Cosine (TF-IDF)</th><th>Jaccard (trigrams)</th>
<th>Overall score</th></tr>
<tr><td>{cosine:.3f}</td><td>{jaccard:.3f}</td><td>{score:.1f}%</td></tr>
</table>
<h2>Matched passages ({count})</h2>
{passages}
<h2>Both documents</h2>
<div class="columns">
<div class="box"><h3>{name_a}</h3><div class="text">{text_a}</div></div>
<div class="box"><h3>{name_b}</h3><div class="text">{text_b}</div></div>
</div>
{chart}
<p class="muted">Made by Huda Jamal Hasan Hammad (202310723),
Jinan Amjad Asad (202310582) and Orob Ghanem (202310588)</p>
</body></html>
"""


def highlight(text, ranges):
    """Return the text as safe HTML with the given ranges in <mark>."""
    merged = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    parts = []
    cursor = 0
    for start, end in merged:
        parts.append(escape(text[cursor:start]))
        parts.append("<mark>{}</mark>".format(escape(text[start:end])))
        cursor = end
    parts.append(escape(text[cursor:]))
    return "".join(parts)


def highlighted_documents(result):
    """Return the HTML of both documents with every passage marked."""
    ranges_a = [r for item in result["passages"] for r in item["ranges_a"]]
    ranges_b = [r for item in result["passages"] for r in item["ranges_b"]]
    return (
        highlight(result["doc_a"].text, ranges_a),
        highlight(result["doc_b"].text, ranges_b),
    )


def _passages_table(passages):
    """Return the HTML table of the matched passages."""
    if not passages:
        return "<p>No shared passage of 5 words or more was found.</p>"
    rows = [
        "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
            number,
            escape(item["text"]),
            escape(" ".join(item["sentences_a"])),
            escape(" ".join(item["sentences_b"])),
        )
        for number, item in enumerate(passages, start=1)
    ]
    return (
        "<table><tr><th>#</th><th>Passage</th><th>Original in A</th>"
        "<th>Original in B</th></tr>{}</table>".format("".join(rows))
    )


def build_html(result, chart_path=None):
    """Return the full HTML report of one comparison as a string."""
    chart = ""
    if chart_path:
        # The picture is stored inside the page, so the file can be shared.
        with open(chart_path, "rb") as file:
            data = base64.b64encode(file.read()).decode("ascii")
        chart = (
            "<h2>Scores of the 5 test pairs</h2>"
            '<img alt="Bar chart of the test scores" '
            'src="data:image/png;base64,{}">'.format(data)
        )
    text_a, text_b = highlighted_documents(result)
    return PAGE.format(
        name_a=escape(result["doc_a"].name),
        name_b=escape(result["doc_b"].name),
        date=datetime.now().strftime("%Y-%m-%d %H:%M"),
        colour=COLOURS[result["verdict"]],
        verdict=result["verdict"],
        meaning=MEANINGS[result["verdict"]],
        score=result["score"],
        cosine=result["cosine"],
        jaccard=result["jaccard"],
        count=len(result["passages"]),
        passages=_passages_table(result["passages"]),
        text_a=text_a,
        text_b=text_b,
        chart=chart,
    )


def save_report(result, path, chart_path=None):
    """Save the HTML report of one comparison."""
    with open(path, "w", encoding="utf-8") as file:
        file.write(build_html(result, chart_path))


def save_chart(labels, scores, path):
    """Save the bar chart of the test pairs as a PNG file."""
    figure, axis = plt.subplots(figsize=(8, 4.5))
    bars = axis.bar(labels, scores, color="#2e5fb8", width=0.6)
    for bar, score in zip(bars, scores):
        axis.text(bar.get_x() + bar.get_width() / 2, score + 1.5,
                  "{:.1f}%".format(score), ha="center",
                  bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    axis.axhline(HIGH_LIMIT, color=COLOURS["High"], linestyle="--",
                 label="High from {}%".format(HIGH_LIMIT))
    axis.axhline(MEDIUM_LIMIT, color=COLOURS["Medium"], linestyle="--",
                 label="Medium from {}%".format(MEDIUM_LIMIT))
    axis.set_ylim(0, 112)
    axis.set_yticks(range(0, 101, 20))
    axis.set_ylabel("Overall score (%)")
    axis.set_title("Similarity score of the 5 test pairs")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.legend(loc="upper right", frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def print_summary(result, trigram_limit=10):
    """Print the features, the scores and the passages on the screen."""
    for letter in ("a", "b"):
        doc = result["doc_" + letter]
        trigrams = result["ngrams_" + letter]["trigrams"]
        shown = trigrams if trigram_limit is None else trigrams[:trigram_limit]
        print("\n{}: {} stems, {} trigrams".format(
            doc.name, len(doc.stems), len(trigrams)))
        for trigram in shown:
            print("   ", " ".join(trigram))
        if len(shown) < len(trigrams):
            print("    ... (use --all-trigrams to see all)")
    print("\nTF-IDF matrix shape:", result["matrix_shape"])
    print("Cosine similarity  : {:.3f}".format(result["cosine"]))
    print("Jaccard similarity : {:.3f}".format(result["jaccard"]))
    print("Overall score      : {:.1f}%".format(result["score"]))
    print("Verdict            : {} ({})".format(
        result["verdict"], MEANINGS[result["verdict"]]))
    print("\nMatched passages   : {}".format(len(result["passages"])))
    for number, item in enumerate(result["passages"], start=1):
        print("  {}. {}".format(number, item["text"]))
