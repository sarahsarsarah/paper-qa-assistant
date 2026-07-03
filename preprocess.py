"""
Step 2: Clean abstracts and extract key entities/terms with spaCy.

Usage:
    python -m spacy download en_core_web_sm   # one-time model download
    python preprocess.py --in papers.csv --out papers_processed.csv
"""
import argparse
import re

import pandas as pd
import spacy


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_nlp():
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        raise SystemExit(
            "spaCy model not found. Run: python -m spacy download en_core_web_sm"
        )


def extract_entities(nlp, text: str, max_entities: int = 10):
    doc = nlp(text)
    # Keep noun chunks + named entities as a lightweight "keyword" layer.
    # This stands in for the ontology/knowledge-graph metadata mentioned in the job.
    ents = {ent.text.strip() for ent in doc.ents}
    noun_chunks = {chunk.text.strip() for chunk in doc.noun_chunks if len(chunk.text) > 3}
    combined = list(ents | noun_chunks)
    return combined[:max_entities]


def process_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    nlp = load_nlp()
    df["abstract"] = df["abstract"].apply(clean_text)
    df["title"] = df["title"].apply(clean_text)
    df["key_terms"] = df["abstract"].apply(lambda t: "; ".join(extract_entities(nlp, t)))
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_path", type=str, default="papers.csv")
    parser.add_argument("--out", dest="out_path", type=str, default="papers_processed.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.in_path)
    df = process_dataframe(df)
    df.to_csv(args.out_path, index=False)
    print(f"Processed {len(df)} papers -> {args.out_path}")
