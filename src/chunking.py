from src.models import MAX_SOURCE_LENGTH,Chunk, MinimalSource, SourceDocument

def make_chunk(
    document: SourceDocument,
    start: int,
    end: int,
    max_chunk_size: int = MAX_SOURCE_LENGTH,
) -> Chunk:
    if not 1 <= max_chunk_size <= MAX_SOURCE_LENGTH:
        raise ValueError(f"max_chunk_size must be between 1 and {MAX_SOURCE_LENGTH}")
    if not 0 <= start < end <= len(document.text):
        raise ValueError(  "Chunk span must satisfy "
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
