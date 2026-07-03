"""
Step 6: Streamlit demo app.

Run with:
    streamlit run app.py

Make sure you've already run:
    python data_fetch.py --topic "your topic" --max_results 50
    python -m spacy download en_core_web_sm
    python preprocess.py
and set ANTHROPIC_API_KEY in your environment before launching.
"""
import os

import streamlit as st

from embed_search import PaperSearchIndex
from rag import answer_question, summarize_abstract

st.set_page_config(page_title="Scientific Paper Q&A Assistant", layout="wide")
st.title("🔬 Scientific Paper Q&A Assistant")
st.caption(
    "Semantic search + evidence-grounded Q&A over a small library of scientific abstracts."
)


@st.cache_resource(show_spinner="Loading search index (embedding papers)...")
def get_index(csv_path: str):
    return PaperSearchIndex(csv_path)


if not os.environ.get("ANTHROPIC_API_KEY"):
    st.warning("Set the ANTHROPIC_API_KEY environment variable before asking questions.")

csv_path = st.sidebar.text_input("Processed papers CSV", value="papers_processed.csv")
top_k = st.sidebar.slider("Number of papers to retrieve", 1, 10, 5)

try:
    index = get_index(csv_path)
except FileNotFoundError:
    st.error(
        f"Couldn't find '{csv_path}'. Run data_fetch.py and preprocess.py first."
    )
    st.stop()

query = st.text_input("Ask a research question:", placeholder="e.g. How is AI used to detect cancer early?")

if st.button("Search & Answer") and query:
    with st.spinner("Retrieving relevant papers..."):
        results = index.search(query, top_k=top_k)

    st.subheader("Retrieved Papers")
    for r in results:
        with st.expander(f"{r['title']}  (score: {r['score']:.3f})"):
            st.write(r["abstract"])
            if r.get("key_terms"):
                st.markdown(f"**Key terms:** {r['key_terms']}")
            st.markdown(f"[View source]({r['url']})")
            if st.button(f"Summarize this abstract", key=f"sum_{r['url']}"):
                with st.spinner("Summarizing..."):
                    st.info(summarize_abstract(r["abstract"]))

    st.subheader("Grounded Answer")
    with st.spinner("Generating answer from retrieved sources..."):
        answer = answer_question(query, results)
    st.write(answer)
