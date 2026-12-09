from pathlib import Path

from src.corpus import read_source
from src.models import MAX_SOURCE_LENGTH, MinimalSource


def extract_source_text(
    source: MinimalSource,
    project_root: Path,
) -> str:

    if not project_root.is_absolute():
        raise ValueError("project_root must be absolute")

    source_path = (project_root / source.file_path).resolve()

    try:
        source_path.relative_to(project_root)
    except ValueError as error:
        raise ValueError(
            f"Source path escapes project root: {source.file_path}"
        ) from error

    source_text = read_source(source_path)
    start = source.first_character_index
    end = source.last_character_index

    if not 0 <= start < end <= len(source_text):
        raise ValueError(
            f"Invalid source span [{start}, {end}) for "
            f"{source.file_path}"
        )

    if end - start > MAX_SOURCE_LENGTH:
        raise ValueError(
            f"Source span exceeds {MAX_SOURCE_LENGTH} characters: "
            f"{source.file_path}"
        )

    return source_text[start:end]


def build_context(
    sources: list[MinimalSource],
    project_root: Path,
    max_context_characters: int,
) -> str:

    if max_context_characters < 1:
        raise ValueError(
            "max_context_characters must be greater than or equal to 1"
        )

    blocks: list[str] = []

    for rank, source in enumerate(sources, start=1):
        source_text = extract_source_text(source, project_root)

        block = (
            f"[Source {rank}]\n"
            f"file_path: {source.file_path}\n"
            "character_span: "
            f"[{source.first_character_index}, "
            f"{source.last_character_index})\n\n"
            f"{source_text}"
        )

        candidate_context = "\n\n".join([*blocks, block])

        if len(candidate_context) > max_context_characters:
            break

        blocks.append(block)

    return "\n\n".join(blocks)
