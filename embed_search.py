"""
Step 3: Embed abstracts and run semantic search (cosine similarity).

This is the "vector store" of the RAG pipeline. Kept simple with NumPy
so the mechanics are transparent -- no external vector DB required.

Usage (as a library):
    from embed_search import PaperSearchIndex
    index = PaperSearchIndex("papers_processed.csv")
    results = index.search("How is AI used to diagnose cancer?", top_k=5)
"""
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


class PaperSearchIndex:
    def __init__(self, csv_path: str, model_name: str = "all-MiniLM-L6-v2"):
        self.df = pd.read_csv(csv_path)
        self.model = SentenceTransformer(model_name)
        # Embed title + abstract together for richer semantic signal.
        texts = (self.df["title"] + ". " + self.df["abstract"]).tolist()
        self.embeddings = self.model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True
        )

    def search(self, query: str, top_k: int = 5):
        query_vec = self.model.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        )[0]
        # Since embeddings are normalized, dot product == cosine similarity.
        scores = self.embeddings @ query_vec
        top_idx = np.argsort(-scores)[:top_k]

        results = []
        for i in top_idx:
            row = self.df.iloc[i]
            results.append(
                {
                    "title": row["title"],
                    "abstract": row["abstract"],
                    "key_terms": row.get("key_terms", ""),
                    "url": row["url"],
                    "score": float(scores[i]),
                }
            )
        return results


if __name__ == "__main__":
    index = PaperSearchIndex("papers_processed.csv")
    query = "How is machine learning used for early disease detection?"
    hits = index.search(query, top_k=5)
    for h in hits:
        print(f"[{h['score']:.3f}] {h['title']}")
