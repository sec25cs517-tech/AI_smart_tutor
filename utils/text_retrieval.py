
"""Lightweight keyword-based retrieval from complete PDF text."""

import re


def _normalize(text: str) -> str:
    """Convert text to lowercase words for matching."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def retrieve_relevant_text(
    study_material: str,
    query: str,
    max_characters: int = 5000,
    chunk_size: int = 1000,
    overlap: int = 200,
) -> str:
    """Find relevant chunks throughout the complete study material."""

    material = study_material.strip()
    search_query = query.strip()

    if not material:
        return ""

    if not search_query:
        return material[:max_characters]

    if max_characters <= 0 or chunk_size <= 0:
        raise ValueError("Character limits must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")

    words = re.findall(r"\S+", material)
    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + chunk_size])
        if chunk:
            chunks.append(chunk)

    query_words = set(_normalize(search_query).split())

    scored_chunks = []

    for index, chunk in enumerate(chunks):
        chunk_words = set(_normalize(chunk).split())
        score = len(query_words.intersection(chunk_words))

        if score > 0:
            scored_chunks.append((score, index, chunk))

    if not scored_chunks:
        return material[:max_characters]

    # Prefer the most relevant chunks, preserving their original order.
    scored_chunks.sort(key=lambda item: (-item[0], item[1]))

    selected = []
    total_characters = 0

    for _, _, chunk in scored_chunks:
        remaining = max_characters - total_characters

        if remaining <= 0:
            break

        if len(chunk) > remaining:
            if not selected:
                selected.append(chunk[:remaining])
            break

        selected.append(chunk)
        total_characters += len(chunk) + 2

    return "\n\n".join(selected)
