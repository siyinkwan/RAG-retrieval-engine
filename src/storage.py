from pathlib import Path
import math

from src.models import LexicalIndex


def save_index(index: LexicalIndex, index_path: Path) -> None:

    serialized = index.model_dump_json()
    index_path.parent.mkdir(parents=True, exist_ok=True)

    with index_path.open("w", encoding="utf-8") as index_file:
        index_file.write(serialized)


def validate_index(index: LexicalIndex) -> None:

    document_count = len(index.chunks)

    if len(index.document_lengths) != document_count:
        raise ValueError(
            "document_lengths must contain one entry per chunk"
        )

    for document_id, length in enumerate(index.document_lengths):
        if length < 0:
            raise ValueError(
                f"Chunk {document_id} has a negative document length")

    counted_lengths: list[int] = [0] * document_count

    for term, postings in index.postings.items():
        for document_id, frequency in postings.items():
            if not 0 <= document_id < document_count:
                raise ValueError(
                    f"Term {term!r} references invalid chunk ID "
                    f"{document_id}"
                )
            if frequency <= 0:
                raise ValueError(
                    f"Term {term!r} has nonpositive frequency "
                    f"{frequency} in chunk {document_id}"
                )

            counted_lengths[document_id] += frequency

    for document_id, counted_length in enumerate(counted_lengths):
        stored_length = index.document_lengths[document_id]

        if stored_length != counted_length:
            raise ValueError(
                f"Chunk {document_id} has document length "
                f"{stored_length}, but its postings total {counted_length}"
            )

    expected_average = (
        sum(index.document_lengths) / document_count
        if document_count
        else 0.0
    )

    if not math.isclose(
        index.average_document_length,
        expected_average,
        rel_tol=1e-9,
        abs_tol=0.0,
    ):
        raise ValueError(
            f"average_document_length is {index.average_document_length}, "
            f"but expected {expected_average}"
        )


def load_index(index_path: Path) -> LexicalIndex:

    with index_path.open("r", encoding="utf-8") as index_file:
        serialized = index_file.read()

    index: LexicalIndex = LexicalIndex.model_validate_json(serialized)
    validate_index(index)

    return index
