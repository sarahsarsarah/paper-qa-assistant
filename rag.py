"""
Step 4 & 5: Generate grounded answers (RAG) and plain-language summaries
using the Claude API.

Requires an ANTHROPIC_API_KEY environment variable.

Usage (as a library):
    from rag import answer_question, summarize_abstract
    answer = answer_question(query, retrieved_papers)
    summary = summarize_abstract(abstract_text)
"""
import os

import anthropic

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
MODEL = "claude-sonnet-4-6"


def _format_context(papers: list[dict]) -> str:
    blocks = []
    for i, p in enumerate(papers, start=1):
        blocks.append(
            f"[Source {i}] Title: {p['title']}\nURL: {p['url']}\nAbstract: {p['abstract']}"
        )
    return "\n\n".join(blocks)


def answer_question(query: str, papers: list[dict]) -> str:
    """
    RAG step: answer a question using ONLY the retrieved abstracts,
    and cite which source(s) were used. This is the "evidence-grounded
    generation" pattern from the job description.
    """
    context = _format_context(papers)
    prompt = f"""You are a research assistant. Answer the question using ONLY the
information in the sources below. Do not use outside knowledge. If the sources
don't contain enough information, say so clearly.

After your answer, list which Source numbers you used.

Sources:
{context}

Question: {query}
"""
    response = client.messages.create(
        model=MODEL,
        max_tokens=600,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


def summarize_abstract(abstract: str) -> str:
    """Summarize a single abstract in plain, non-expert language."""
    prompt = f"""Summarize the following scientific abstract in 3-4 sentences,
for someone with no background in the field. Avoid jargon where possible.

Abstract: {abstract}
"""
    response = client.messages.create(
        model=MODEL,
        max_tokens=250,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text
