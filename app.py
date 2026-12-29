"""Bonus - Web interface built with Streamlit (streamlit run app.py).

Project : Text Similarity & Plagiarism Detector (NLP course, 2026/2027)
Team    : Huda Jamal Hasan Hammad (202310723)
          Jinan Amjad Asad (202310582)
          Orob Ghanem (202310588)
Part by : Orob Ghanem (202310588)
"""

import os
import tempfile

import streamlit as st

from preprocessing import build_document, read_document
from report import MEANINGS, build_html, highlighted_documents
from similarity import compare_documents

FILE_TYPES = ["txt", "pdf", "docx"]


def read_upload(upload):
    """Return the text of an uploaded file."""
    extension = os.path.splitext(upload.name)[1]
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "document" + extension)
        with open(path, "wb") as file:
            file.write(upload.getvalue())
        return read_document(path)


def document_input(letter):
    """Show the inputs of one document and return its name and text."""
    st.subheader("Document " + letter)
    upload = st.file_uploader("Upload a file", type=FILE_TYPES,
                              key="file_" + letter)
    typed = st.text_area("or paste the text here", height=200,
                         key="text_" + letter)
    if upload is not None:
        return upload.name, read_upload(upload)
    return "Text " + letter, typed


def show_result(result):
    """Show the scores, the passages and the highlighted documents."""
    message = "{:.1f}% - {}: {}".format(
        result["score"], result["verdict"], MEANINGS[result["verdict"]])
    show = {"High": st.error, "Medium": st.warning, "Low": st.success}
    show[result["verdict"]](message)

    columns = st.columns(3)
    columns[0].metric("Cosine", "{:.3f}".format(result["cosine"]))
    columns[1].metric("Jaccard", "{:.3f}".format(result["jaccard"]))
    columns[2].metric("Matched passages", len(result["passages"]))

    texts = highlighted_documents(result)
    docs = (result["doc_a"], result["doc_b"])
    for column, doc, text in zip(st.columns(2), docs, texts):
        column.subheader(doc.name)
        column.html('<div style="white-space: pre-wrap">' + text + "</div>")

    st.download_button("Download the HTML report", build_html(result),
                       file_name="report.html", mime="text/html")


def main():
    """Draw the page."""
    st.set_page_config(page_title="Plagiarism Detector", layout="wide")
    st.title("Text Similarity & Plagiarism Detector")
    st.caption("Huda Jamal Hasan Hammad · Jinan Amjad Asad · Orob Ghanem")
    left, right = st.columns(2)
    try:
        with left:
            name_a, text_a = document_input("A")
        with right:
            name_b, text_b = document_input("B")
        if st.button("Compare", type="primary"):
            if not text_a.strip() or not text_b.strip():
                st.info("Add both documents first.")
                return
            # Keep the result, because Streamlit reruns after every click.
            st.session_state["result"] = compare_documents(
                build_document(name_a, text_a),
                build_document(name_b, text_b))
        if "result" in st.session_state:
            show_result(st.session_state["result"])
    except (OSError, ValueError, RuntimeError) as error:
        st.error(str(error))


if __name__ == "__main__":
    main()
