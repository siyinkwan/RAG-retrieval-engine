from src.models import MAX_SOURCE_LENGTH, Chunk, MinimalSource, SourceDocument
import re
import ast


def make_chunk(
    document: SourceDocument,
    start: int,
    end: int,
    max_chunk_size: int = MAX_SOURCE_LENGTH,
) -> Chunk:
    if not 1 <= max_chunk_size <= MAX_SOURCE_LENGTH:
        raise ValueError(
            f"max_chunk_size must be between 1 and {MAX_SOURCE_LENGTH}")
    if not 0 <= start < end <= len(document.text):
        raise ValueError("Chunk span must satisfy "
                         "0 <= start < end <= document length")
    if end - start > max_chunk_size:
        raise ValueError(
            f"Chunk span exceeds max_chunk_size={max_chunk_size}"
        )

    source = MinimalSource(
        file_path=document.file_path,
        first_character_index=start,
        last_character_index=end,
    )
    return Chunk(
        source=source,
        text=document.text[start:end],
    )


def _paragraph_span(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    offset = 0
    previous_blank = False

    for line in text.splitlines(keepends=True):
        blank = line.strip(" \t\r\n") == ""
        if previous_blank and not blank:
            spans.append((start, offset))
            start = offset

        offset += len(line)
        previous_blank = blank

    if start < len(text):
        spans.append((start, len(text)))

    return spans


def _line_offsets(text: str) -> list[int]:
    offsets: list[int] = [0]

    for match in re.finditer(r"\r\n|\r|\n", text):
        offsets.append(match.end())

    if offsets[-1] != len(text):
        offsets.append(len(text))

    return offsets


def _python_spans(text: str) -> list[tuple[int, int]]:
    tree = ast.parse(text)
    offsets = _line_offsets(text)
    boundaries: set[int] = {0, len(text)}

    definition_types = (
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.ClassDef
    )

    for node in tree.body:
        if not isinstance(node, definition_types):
            continue

        first_line = node.lineno

        for decorator in node.decorator_list:
            first_line = min(first_line, decorator.lineno)

        boundaries.add(offsets[first_line - 1])

    ordered = sorted(boundaries)

    return [
        (start, end)
        for start, end in zip(ordered, ordered[1:])
    ]


def _pack_span(
        document: SourceDocument,
        spans: list[tuple[int, int]],
        max_chunk_size: int,
) -> list[Chunk]:
    if not 1 <= max_chunk_size <= MAX_SOURCE_LENGTH:
        raise ValueError(
            f"max_chunk_size must be between 1 and {MAX_SOURCE_LENGTH}"
        )

    chunks: list[Chunk] = []
    chunk_start = 0
    chunk_end = 0

    for span_start, span_end in spans:
        if (
            span_end - chunk_start > max_chunk_size
            and chunk_end > chunk_start
        ):
            chunks.append(
                make_chunk(document, chunk_start, chunk_end, max_chunk_size)
            )
            chunk_start = span_start

        while span_end - chunk_start > max_chunk_size:
            split_end = chunk_start + max_chunk_size
            chunks.append(
                make_chunk(document, chunk_start, split_end, max_chunk_size)
            )
            chunk_start = split_end

        chunk_end = span_end

    if chunk_start < chunk_end:
        chunks.append(
            make_chunk(document, chunk_start, chunk_end, max_chunk_size)
        )

    return chunks


def chunk_text(
        document: SourceDocument,
        max_chunk_size: int = MAX_SOURCE_LENGTH,
) -> list[Chunk]:
    spans = _paragraph_span(document.text)
    return _pack_span(document, spans, max_chunk_size)


def chunk_python(
        document: SourceDocument,
        max_chunk_size: int = MAX_SOURCE_LENGTH,
) -> list[Chunk]:
    try:
        spans = _python_spans(document.text)
    except SyntaxError:
        spans = _paragraph_span(document.text)

    return _pack_span(document, spans, max_chunk_size)
