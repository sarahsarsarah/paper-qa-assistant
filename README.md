# Scientific Paper Q&A Assistant

A small RAG (Retrieval-Augmented Generation) pipeline that searches a library
of scientific abstracts and answers research questions with evidence-grounded,
citable answers.

## What it executes

| Task                               | Where it lives                          |
|------------------------------------|------------------------------------------|
| Unstructured text handling         | `data_fetch.py`, `preprocess.py`        |
| Entity extraction / lightweight ontology | `preprocess.py` (spaCy NER)       |
| Embeddings & semantic search       | `embed_search.py`                       |
| Evidence-grounded generation (RAG) | `rag.py::answer_question`               |
| Summarization                      | `rag.py::summarize_abstract`            |
| Production-facing interface        | `app.py` (Streamlit)                    |

## Sample Output: Retrieval Quality Matters

A real example from testing this pipeline, kept here because it demonstrates
something more useful than a single clean run: what happens when retrieval
is weak versus strong, and how the system behaves in each case.

**Attempt 1: mismatched topic and query**
The paper library was fetched with `TOPIC = "climate change"` (broad), then
queried with `QUERY = "How are climate change and extreme weather events
affecting agriculture?"` (narrower, agriculture-specific). Retrieval scores
came back low (0.16–0.26), and the retrieved papers were about financial
climate risk and rainfall downscaling, related to climate, but not to
agriculture. The model correctly refused to overreach:

> "Based on the provided sources, there is **insufficient information** to
> fully answer this question... None of these sources provide substantive
> information about agriculture's specific vulnerability or response to
> climate change and extreme weather."

This is the evidence-grounded generation constraint working as intended —
the model did not fill the gap with outside knowledge just because the
question was still "climate-adjacent."

**Attempt 2: aligned topic and query**
Re-fetching with `TOPIC = "climate change agriculture crop yield"` (matching
the query's actual subject) raised retrieval scores to 0.50–0.66. The
model then produced a well-cited answer synthesizing all 5 sources, correctly
attributing specific findings to specific papers (e.g., linking extreme-heat
impacts on Peruvian subsistence farmers to Source 1, kiwifruit yield variance
to Source 2), and organizing the answer into clear themes (yield impacts,
farmer behavioral responses, food security, management strategies).

**Takeaway:** retrieval quality is the bottleneck for RAG systems, not the
generation step. A well-prompted LLM will not compensate for irrelevant
retrieved context, and arguably shouldn't. Aligning the corpus-building
step (`TOPIC`) with the actual questions users will ask is critical.

## Architecture

```
arXiv API --> data_fetch.py --> papers.csv
                                    |
                                    v
                          preprocess.py (clean + NER)
                                    |
                                    v
                          papers_processed.csv
                                    |
                                    v
                    embed_search.py (sentence-transformers)
                                    |
                                    v
                          vector similarity search
                                    |
                       top-k relevant abstracts
                                    |
                                    v
                    rag.py (Claude API, grounded prompt)
                                    |
                                    v
                    answer with citations + summaries
                                    |
                                    v
                          app.py (Streamlit UI)
```

## Two ways to run this

- **Script version** (files listed above): run from the command line, good
  for production-style usage or scheduling.
- **Notebook version** (`paper_qa_assistant.ipynb`): the same pipeline as a
  single click-to-run Jupyter notebook, better for exploration and demos.

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
export ANTHROPIC_API_KEY=your_key_here
```

## Run the pipeline

```bash
# 1. Pull papers on a topic you know well
python data_fetch.py --topic "machine learning cancer detection" --max_results 50

# 2. Clean text and extract key terms
python preprocess.py --in papers.csv --out papers_processed.csv

# 3. Launch the app
streamlit run app.py
```

## Notes / possible extensions

- Swap the NumPy cosine-similarity search for a real vector DB (FAISS or
  Chroma) if the paper library grows beyond a few thousand documents.
- Swap `en_core_web_sm` for a domain-specific NER model (e.g. SciSpaCy) for
  better extraction of scientific terms like genes, chemicals, or diseases.
- Add a basic knowledge graph: store extracted entities as nodes and
  co-occurrence in the same abstract as edges (Neo4j or networkx).
- Add simple evaluation: a handful of known question/answer pairs to check
  retrieval quality and catch model drift over time.
