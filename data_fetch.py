"""
Step 1: Pull scientific abstracts from the free arXiv API and save to CSV.

Usage:
    python data_fetch.py --topic "machine learning in medicine" --max_results 50
"""
import argparse
import csv
import re
import time
import urllib.request
import xml.etree.ElementTree as ET

ARXIV_API_URL = "http://export.arxiv.org/api/query"
NAMESPACE = {"atom": "http://www.w3.org/2005/Atom"}


def fetch_arxiv(topic: str, max_results: int = 50):
    """Query arXiv and return a list of dicts: title, abstract, authors, year, url."""
    terms = "+AND+".join(f"all:{w}" for w in topic.split())
    params = f"search_query={terms}&start=0&max_results={max_results}"
    url = f"{ARXIV_API_URL}?{params}"

    with urllib.request.urlopen(url) as response:
        raw = response.read()

    root = ET.fromstring(raw)
    entries = []
    for entry in root.findall("atom:entry", NAMESPACE):
        title = entry.find("atom:title", NAMESPACE).text.strip()
        title = re.sub(r"\s+", " ", title)

        abstract = entry.find("atom:summary", NAMESPACE).text.strip()
        abstract = re.sub(r"\s+", " ", abstract)

        authors = [
            a.find("atom:name", NAMESPACE).text
            for a in entry.findall("atom:author", NAMESPACE)
        ]

        published = entry.find("atom:published", NAMESPACE).text
        year = published[:4]

        link = entry.find("atom:id", NAMESPACE).text

        entries.append(
            {
                "title": title,
                "abstract": abstract,
                "authors": "; ".join(authors),
                "year": year,
                "url": link,
            }
        )
    return entries


def save_csv(entries, path="papers.csv"):
    if not entries:
        print("No entries to save.")
        return
    fieldnames = ["title", "abstract", "authors", "year", "url"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(entries)
    print(f"Saved {len(entries)} papers to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", type=str, required=True, help="Search topic, e.g. 'climate change'")
    parser.add_argument("--max_results", type=int, default=50)
    parser.add_argument("--out", type=str, default="papers.csv")
    args = parser.parse_args()

    print(f"Fetching up to {args.max_results} papers on '{args.topic}' from arXiv...")
    papers = fetch_arxiv(args.topic, args.max_results)
    time.sleep(1)  # be polite to the API
    save_csv(papers, args.out)
