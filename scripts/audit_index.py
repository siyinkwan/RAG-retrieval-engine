"""Build, audit, and smoke-test a persisted lexical index."""

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Sequence

from src.corpus import discover_files, read_source
from src.indexing import index_corpus
from src.lexical import retrieve
from src.models import LexicalIndex, MinimalSource
from src.storage import load_index

PROJECT_ROOT = Path(__file__).resolve().parents[1]


DEFAULT_QUERIES = ("max_model_len", "prefix caching", "LoRA")


def audit_provenance(index: LexicalIndex, project_root: Path) -> None:
    """Verify every chunk points to its exact original source substring.

    Args:
        index: Loaded index whose chunks will be checked.
        project_root: Absolute project directory containing indexed sources.

    Raises:
        AssertionError: If a source location or chunk text is inconsistent.
    """
    source_texts: dict[str, str] = {}

    for chunk_id, chunk in enumerate(index.chunks):
        source = chunk.source
        source_text = source_texts.get(source.file_path)

        if source_text is None:
            source_path = project_root / source.file_path
            source_text = read_source(source_path)
            source_texts[source.file_path] = source_text

        start = source.first_character_index
        end = source.last_character_index

        assert 0 <= start < end <= len(source_text), (
            f"Chunk {chunk_id} has invalid span [{start}, {end}) "
            f"for {source.file_path}"
        )
        assert end - start <= 2000, (
            f"Chunk {chunk_id} exceeds the 2000-character source "
            "limit"
        )
        assert chunk.text == source_text[start:end], (
            f"Chunk {chunk_id} text differs from {source.file_path} "
            f"at [{start}, {end})"
        )


def print_search_results(
    query: str,
    index: LexicalIndex,
    project_root: Path,
    k: int,
) -> list[MinimalSource]:
    """Print ranked sources and a short preview for one query."""
    sources = retrieve(query, index, k=k)
    print(f"\nQuery: {query!r} ({len(sources)} results)")

    for rank, source in enumerate(sources, start=1):
        source_text = read_source(project_root / source.file_path)
        preview = source_text[
            source.first_character_index:source.last_character_index
        ].replace("\n", "\\n")
        print(
            f"  {rank}. {source.file_path} "
            f"[{source.first_character_index}, "
            f"{source.last_character_index})"
        )
        print(f"     {preview[:160]}")

    return sources


def check_fresh_process(
    index_path: Path,
    query: str,
    expected: list[MinimalSource],
    k: int,
) -> None:
    """Verify another process loads the same index and retrieves alike."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.audit_index",
            "--fresh-search-only",
            "--index-path",
            str(index_path),
            "--query",
            query,
            "--k",
            str(k),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    actual = json.loads(result.stdout)
    expected_json = [source.model_dump() for source in expected]

    assert actual == expected_json, (
        "Fresh-process search results differ from the in-process results"
    )


def run_audit(args: argparse.Namespace) -> None:
    """Build an index, verify provenance, and print retrieval smoke tests."""
    project_root = args.project_root.resolve()
    corpus_root = args.corpus_root.resolve()
    index_path = args.index_path.resolve()
    files = discover_files(corpus_root)

    started_at = time.perf_counter()
    index_corpus(
        corpus_root=corpus_root,
        project_root=project_root,
        index_path=index_path,
        max_chunk_size=args.max_chunk_size,
    )
    elapsed_seconds = time.perf_counter() - started_at

    index = load_index(index_path)
    audit_provenance(index, project_root)

    chunks_by_file: defaultdict[str, int] = defaultdict(int)
    for chunk in index.chunks:
        chunks_by_file[chunk.source.file_path] += 1

    zero_token_chunks = sum(
        length == 0 for length in index.document_lengths
    )

    print("\nIndex audit passed")
    print(f"  Indexing duration: {elapsed_seconds:.2f} seconds")
    print(f"  Supported input files: {len(files)}")
    print(f"  Indexed source files: {len(chunks_by_file)}")
    print(f"  Chunks: {len(index.chunks)}")
    print(f"  Distinct terms: {len(index.postings)}")
    print(f"  Zero-token chunks: {zero_token_chunks}")
    print(f"  Index size: {index_path.stat().st_size} bytes")

    first_query = args.queries[0]
    first_results: list[MinimalSource] = []
    for query in args.queries:
        results = print_search_results(
            query, index, project_root, args.k
        )
        if query == first_query:
            first_results = results

    check_fresh_process(
        index_path,
        first_query,
        first_results,
        args.k,
    )
    print("\nFresh-process search check passed")


def parse_args(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line settings for a corpus index audit."""
    parser = argparse.ArgumentParser(
        description="Build and audit a persisted lexical index."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="Project root used to reconstruct source paths.",
    )
    parser.add_argument(
        "--corpus-root",
        type=Path,
        default=PROJECT_ROOT / "data/raw/vllm-0.10.1",
        help="Corpus directory to index.",
    )
    parser.add_argument(
        "--index-path",
        type=Path,
        default=PROJECT_ROOT / "data/processed/vllm_index.json",
        help="JSON file written by the indexing run.",
    )
    parser.add_argument(
        "--max-chunk-size",
        type=int,
        default=2000,
        help="Maximum source characters in each chunk.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Number of sources printed for each smoke-test query.",
    )
    parser.add_argument(
        "--query",
        dest="queries",
        action="append",
        default=[],
        help="Smoke-test query; repeat the option for multiple queries.",
    )
    parser.add_argument(
        "--fresh-search-only",
        action="store_true",
        help=argparse.SUPPRESS,
    )

    args = parser.parse_args(arguments)
    if not args.queries:
        args.queries = list(DEFAULT_QUERIES)

    return args


def main() -> None:
    """Run the selected audit mode."""
    args = parse_args()

    if args.fresh_search_only:
        index = load_index(args.index_path.resolve())
        sources = retrieve(args.queries[0], index, k=args.k)
        print(json.dumps([source.model_dump() for source in sources]))
        return

    run_audit(args)


if __name__ == "__main__":
    main()
