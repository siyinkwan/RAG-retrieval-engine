from pathlib import Path
from src.indexing import index_corpus
from src.lexical import retrieve
from src.models import (
    MAX_SOURCE_LENGTH,
    MinimalSearchResults,
    StudentSearchResults,
    UnansweredQuestion,
)
from src.storage import load_index


def resolve_from_project(project_root: Path, value: str) -> Path:

    path = Path(value)

    if path.is_absolute():
        return path.resolve()

    return (project_root / path).resolve()


class RagCli:

    def index(
            self,
            max_chunk_size: int = MAX_SOURCE_LENGTH,
            corpus_root: str = "data/raw/vllm-0.10.1",
            index_path: str = "data/processed/vllm_index.json",
    ) -> None:

        project_root = Path.cwd().resolve()

        index_corpus(
            corpus_root=(project_root / corpus_root).resolve(),
            project_root=project_root,
            index_path=(project_root / index_path).resolve(),
            max_chunk_size=max_chunk_size,
        )

    def search(
            self,
            query: str,
            k: int = 5,
            index_path: str = "data/processed/vllm_index.json",
            output_path: str = (
                "data/output/search_results/single_query.json"
            ),
    ) -> None:

        project_root = Path.cwd().resolve()
        resolved_index_path = resolve_from_project(project_root, index_path,)
        resolved_output_path = resolve_from_project(
            project_root,
            output_path,
        )

        index = load_index(resolved_index_path)
        question = UnansweredQuestion(question=query)
        sources = retrieve(query, index, k=k)

        result = MinimalSearchResults(
            question_id=question.question_id,
            question=question.question,
            retrieved_sources=sources,
        )
        output = StudentSearchResults(
            search_results=[result],
            k=k,
        )

        resolved_output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with resolved_output_path.open(
            "w",
            encoding="utf-8",
        ) as output_file:
            output_file.write(output.model_dump_json(indent=2))

        print(f"Saved search results to {resolved_output_path}")