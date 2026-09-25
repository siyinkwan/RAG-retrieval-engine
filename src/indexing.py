import sys
from pathlib import Path

from tqdm import tqdm

from src.chunking import chunk_python, chunk_text
from src.corpus import discover_files, load_document
from src.lexical import build_index
from src.models import MAX_SOURCE_LENGTH, Chunk
from src.storage import save_index, validate_index

def index_corpus(
        corpus_root: Path,
        project_root: Path,
        index_path: Path,
        max_chunk_size: int = MAX_SOURCE_LENGTH,
) -> None:

    if not 1 <= max_chunk_size <= MAX_SOURCE_LENGTH:
        raise ValueError(
            f"max_chunk_size must be between 1 and {MAX_SOURCE_LENGTH}"
        )

    if not all(
        path.is_absolute()
        for path in (corpus_root, project_root, index_path)
    ):
        raise ValueError(
            "corpus_root, project_root, and index_path must be absolute"
        )
    
    if not corpus_root.exists():
        raise FileNotFoundError(
            f"Corpus root does not exist: {corpus_root}"
        )
    
    if not corpus_root.is_dir():
        raise NotADirectoryError(
            f"Corpus root is not a directory: {corpus_root}"
        )

    if index_path.is_relative_to(corpus_root):
        raise ValueError("The index must be saved outside the corpus")

    files = discover_files(corpus_root)
    chunks: list[Chunk] = []
    skipped_files = 0

    with tqdm(files, desc="Indexing", unit="file") as progress:
        for file_path in progress:
            try:
                document = load_document(file_path, project_root)
            except (OSError, UnicodeDecodeError) as error:
                skipped_files += 1
                progress.write(
                    f"Skipping {file_path}: {error}",
                    file=sys.stderr,
                )
                continue

            if file_path.suffix == ".py":
                file_chunks = chunk_python(document, max_chunk_size)
            else:
                file_chunks = chunk_text(document, max_chunk_size)

            chunks.extend(file_chunks)

    if not chunks:
        raise ValueError(
            f"No chunks were produced from {corpus_root}; "
            f"discovered {len(files)} files, skipped {skipped_files}"
    )

    index = build_index(chunks)
    validate_index(index)
    save_index(index, index_path)

    print(
        f"Saved {len(chunks)} chunks to {index_path}. "
        f"Skipped {skipped_files} files."
    )