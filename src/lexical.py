import re
from collections import Counter
from pathlib import PurePosixPath
from src.models import MAX_SOURCE_LENGTH, Chunk, LexicalIndex, MinimalSource
import math

_WORD_PATTERN = re.compile(r"[A-Za-z0-9_]+")
_ACRONYM_BOUNDARY = re.compile(r"([A-Z]+)([A-Z][a-z])")
_CAMEL_BOUNDARY = re.compile(r"([a-z0-9])([A-Z])")
_DOCUMENTATION_SCORE_BOOST = 1.1


def tokenize(text: str) -> list[str]:

    tokens: list[str] = []

    for match in _WORD_PATTERN.finditer(text):
        original = match.group()

        if not original.strip("_"):
            continue

        separated = _ACRONYM_BOUNDARY.sub(r"\1_\2", original)
        separated = _CAMEL_BOUNDARY.sub(r"\1_\2", separated)

        variants = [original, *separated.split("_")]
        seen: set[str] = set()

        for variant in variants:
            token = variant.lower()

            if token and token not in seen:
                tokens.append(token)
                seen.add(token)

    return tokens


def build_index(chunks: list[Chunk]) -> LexicalIndex:
    document_lengths: list[int] = []
    postings: dict[str, dict[int, int]] = {}

    for document_id, chunk in enumerate(chunks):
        tokens = tokenize(chunk.text)
        document_lengths.append(len(tokens))

        term_counts = Counter(tokens)

        for term, frequency in term_counts.items():
            if term not in postings:
                postings[term] = {}

            postings[term][document_id] = frequency

    average_document_length = (
        sum(document_lengths) / len(chunks)
        if chunks
        else 0.0
    )

    return LexicalIndex(
        chunks=chunks,
        document_lengths=document_lengths,
        postings=postings,
        average_document_length=average_document_length,
    )


def bm25_scores(
        query: str,
        index: LexicalIndex,
        k1: float = 1.5,
        b: float = 0.75,
) -> dict[int, float]:
    """
    Okapi BM25 (Best Matching 25) Algorithm Calculation
    k1: Controls term-frequency saturation. Must be positive.
    Smaller k1: scores saturate sooner; additional repetitions matter less.
    Larger k1: repeated occurrences have more influence.

    b: Controls how much chunk length matters, from 0 to 1.
    b = 0: ignore length differences.
    b = 1: apply the full dl/avgdl adjustment.
    b ∈ (0, 1): apply partial length normalization.
    """
    if not math.isfinite(k1) or k1 <= 0:
        raise ValueError("k1 must be a finite number greater than 0")

    if not math.isfinite(b) or not 0 <= b <= 1:
        raise ValueError("b must be a finite number between 0 and 1")

    document_count = len(index.chunks)
    average_length = index.average_document_length

    if document_count == 0 or average_length == 0:
        return {}

    query_terms = dict.fromkeys(tokenize(query))
    scores: dict[int, float] = {}

    for term in query_terms:
        term_postings = index.postings.get(term)

        if term_postings is None:
            continue

        document_frequency = len(term_postings)
        inverse_document_frequency = math.log(
            1
            + (
                document_count - document_frequency + 0.5
            ) / (document_frequency + 0.5)
        )

        # +1 makes sure IDF is non-negative

        for document_id, term_frequency in term_postings.items():
            document_length = index.document_lengths[document_id]
            length_normalization = k1 * (
                1 - b + b * document_length / average_length
            )
            term_score = inverse_document_frequency * (
                term_frequency * (k1 + 1)
                / (term_frequency + length_normalization)
            )
            scores[document_id] = scores.get(document_id, 0.0) + term_score

    return scores


def retrieve(
    query: str,
    index: LexicalIndex,
    k: int = 5,
) -> list[MinimalSource]:

    if k < 0:
        raise ValueError("k must be greater than or equal to 0")

    if k == 0:
        return []

    scores = bm25_scores(query, index)
    ranked_ids = sorted(
        scores,
        key=lambda document_id: (
            -scores[document_id] * (
                _DOCUMENTATION_SCORE_BOOST
                if "docs" in PurePosixPath(
                    index.chunks[document_id].source.file_path
                ).parts
                else 1.0
            ),
            document_id,
        )
    )

    sources: list[MinimalSource] = []

    for document_id in ranked_ids[:k]:
        source = index.chunks[document_id].source
        span_length = (
            source.last_character_index - source.first_character_index
        )

        if span_length > MAX_SOURCE_LENGTH:
            raise ValueError(
                f"Source in chunk {document_id} exceeds "
                f"{MAX_SOURCE_LENGTH} characters: {source.file_path}"
            )

        sources.append(source)

    return sources
