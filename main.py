"""Main program: runs the four modules on two documents.

Project : Text Similarity & Plagiarism Detector (NLP course, 2026/2027)
Team    : Huda Jamal Hasan Hammad (202310723)
          Jinan Amjad Asad (202310582)
          Orob Ghanem (202310588)
Part by : Huda Jamal Hasan Hammad (202310723)
"""

import argparse
import csv
import os
import sys

from preprocessing import build_document, load_document
from report import print_summary, save_chart, save_report
from similarity import compare_documents

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.join(PROJECT_DIR, "tests")
TEST_PAIRS = [
    ("T1", "Identical", "High"),
    ("T2", "Word forms", "High"),
    ("T3", "Reordered", "High"),
    ("T4", "Half copied", "Medium"),
    ("T5", "Unrelated", "Low"),
]


def run_test_pairs():
    """Compare the 5 test pairs and return their results in order."""
    results = []
    for code, _, _ in TEST_PAIRS:
        path_a = os.path.join(TESTS_DIR, code + "_a.txt")
        path_b = os.path.join(TESTS_DIR, code + "_b.txt")
        results.append(
            compare_documents(load_document(path_a), load_document(path_b))
        )
    return results


def save_test_chart(results, output_dir):
    """Save the bar chart of the test pairs and return its path."""
    path = os.path.join(output_dir, "chart.png")
    labels = ["{}\n{}".format(code, name) for code, name, _ in TEST_PAIRS]
    save_chart(labels, [result["score"] for result in results], path)
    return path


def run_all_tests(output_dir):
    """Run the 5 test pairs; save the reports, the table and the chart."""
    results = run_test_pairs()
    chart_path = save_test_chart(results, output_dir)
    line = "{:<4}{:<13}{:>7}{:>9}{:>9}  {:<9}{}"
    print(line.format("", "Pair", "Cosine", "Jaccard", "Score",
                      "Verdict", "Expected"))
    rows = [["pair", "type", "cosine", "jaccard", "score",
             "verdict", "expected"]]
    for (code, name, expected), result in zip(TEST_PAIRS, results):
        row = [code, name, "{:.3f}".format(result["cosine"]),
               "{:.3f}".format(result["jaccard"]),
               "{:.1f}".format(result["score"]),
               result["verdict"], expected]
        print(line.format(*row))
        rows.append(row)
        save_report(result, os.path.join(output_dir, code + "_report.html"),
                    chart_path)
    table_path = os.path.join(output_dir, "results.csv")
    with open(table_path, "w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows(rows)
    print("\nReports, results.csv and chart.png are in:", output_dir)


def run_comparison(doc_a, doc_b, output_dir, all_trigrams):
    """Compare two documents, print the result and save the report."""
    result = compare_documents(doc_a, doc_b)
    print_summary(result, None if all_trigrams else 10)
    chart_path = None
    try:
        chart_path = save_test_chart(run_test_pairs(), output_dir)
    except FileNotFoundError:
        print("\nThe tests/ folder is not complete, so no chart was made.")
    report_path = os.path.join(output_dir, "report.html")
    save_report(result, report_path, chart_path)
    print("\nReport saved:", report_path)
    if chart_path:
        print("Chart saved :", chart_path)


def parse_arguments():
    """Read the command line options."""
    parser = argparse.ArgumentParser(
        description="Compare two documents and report how similar they are.")
    parser.add_argument("files", nargs="*", metavar="FILE",
                        help="two .txt, .pdf or .docx files")
    parser.add_argument("--text", nargs=2, metavar=("TEXT_A", "TEXT_B"),
                        help="compare two texts typed directly")
    parser.add_argument("--tests", action="store_true",
                        help="run the 5 test pairs")
    parser.add_argument("--all-trigrams", action="store_true",
                        help="print every trigram, not only the first 10")
    parser.add_argument("--output", default="output",
                        help="folder for the results (default: output)")
    options = parser.parse_args()
    if not options.tests and not options.text and len(options.files) != 2:
        parser.error("give two files, for example: "
                     "python main.py docA.txt docB.txt")
    return options


def main():
    """Run the program."""
    options = parse_arguments()
    try:
        os.makedirs(options.output, exist_ok=True)
        if options.tests:
            run_all_tests(options.output)
            return
        if options.text:
            doc_a = build_document("Text A", options.text[0])
            doc_b = build_document("Text B", options.text[1])
        else:
            doc_a = load_document(options.files[0])
            doc_b = load_document(options.files[1])
        run_comparison(doc_a, doc_b, options.output, options.all_trigrams)
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit("Error: {}".format(error))


if __name__ == "__main__":
    main()
