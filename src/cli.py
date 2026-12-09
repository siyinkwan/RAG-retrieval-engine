from pathlib import Path
from tqdm.auto import tqdm
from src.indexing import index_corpus
from src.lexical import retrieve
from src.models import (
    MAX_SOURCE_LENGTH,
    MinimalSearchResults,
    StudentSearchResults,
    UnansweredQuestion,
    MinimalAnswer,
    StudentSearchResultsAndAnswer,
)
from src.storage import load_index
from src.datasets import load_rag_dataset
from src.evaluation import dataset_recall_at_k
from src.searching import search_rag_dataset
from src.context import build_context
from src.generation import QwenGenerator
from src.prompting import build_grounded_prompt


def resolve_from_project(project_root: Path, value: str) -> Path:

    path = Path(value)

    if path.is_absolute():
        return path.resolve()

    return (project_root / path).resolve()


def available_evaluation_ranks(result_k: int) -> list[int]:

    if result_k < 0:
        raise ValueError("Student search-results k must be nonnegative")

    standard_ranks = [1, 3, 5, 10]
    ranks = [rank for rank in standard_ranks if rank <= result_k]

    if result_k not in ranks:
        ranks.append(result_k)

    return ranks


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

    def search_dataset(
        self,
        dataset_path: str,
        k: int,
        save_directory: str,
        index_path: str = "data/processed/vllm_index.json",
    ) -> None:

        project_root = Path.cwd().resolve()
        resolved_dataset_path = resolve_from_project(
            project_root,
            dataset_path,
        )
        resolved_index_path = resolve_from_project(
            project_root,
            index_path,
        )
        resolved_save_directory = resolve_from_project(
            project_root,
            save_directory,
        )

        dataset = load_rag_dataset(resolved_dataset_path)
        index = load_index(resolved_index_path)
        results = search_rag_dataset(dataset, index, k=k)

        resolved_save_directory.mkdir(
            parents=True,
            exist_ok=True,
        )
        output_path = resolved_save_directory / resolved_dataset_path.name

        with output_path.open("w", encoding="utf-8") as output_file:
            output_file.write(results.model_dump_json(indent=2))

        print(f"Saved student_search_results to {output_path}")

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
    ) -> None:

        project_root = Path.cwd().resolve()
        results_path = resolve_from_project(
            project_root,
            student_search_results_path,
        )
        ground_truth_path = resolve_from_project(
            project_root,
            dataset_path,
        )

        with results_path.open("r", encoding="utf-8") as results_file:
            serialized_results = results_file.read()

        student_results: StudentSearchResults = (
            StudentSearchResults.model_validate_json(serialized_results)
        )
        ground_truth = load_rag_dataset(ground_truth_path)

        for rank in available_evaluation_ranks(student_results.k):
            score = dataset_recall_at_k(
                student_results,
                ground_truth,
                rank,
            )
            print(f"Recall@{rank}: {score:.2%}")

    def answer(
        self,
        query: str,
        k: int = 5,
        index_path: str = "data/processed/vllm_index.json",
        max_context_characters: int = 6000,
        max_new_tokens: int = 128,
        output_path: str = (
            "data/output/search_results_and_answer/single_query.json"
        )
    ) -> None:
        if not query.strip():
            raise ValueError("query must not be empty")
        if k < 0:
            raise ValueError("k must be greater than or equal to 0")

        project_root = Path.cwd().resolve()
        resolved_index_path = resolve_from_project(project_root, index_path)
        resolved_output_path = resolve_from_project(project_root, output_path)

        index = load_index(resolved_index_path)
        question = UnansweredQuestion(question=query)
        sources = retrieve(query, index, k=k)

        context = build_context(sources=sources,
                                project_root=project_root,
                                max_context_characters=max_context_characters)

        if context:
            prompt = build_grounded_prompt(question=query, context=context)
            answer_text = QwenGenerator().generate(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
            )
        else:
            answer_text = (
                "I don't have enough information in the retrieved sources.")

        answered_question = MinimalAnswer(
            question_id=question.question_id,
            question=question.question,
            retrieved_sources=sources,
            answer=answer_text,
        )
        output = StudentSearchResultsAndAnswer(
            search_results=[answered_question],
            k=k,
        )

        resolved_output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with resolved_output_path.open("w", encoding="utf-8") as output_file:
            output_file.write(output.model_dump_json(indent=2))

        print(f"Saved answer to {resolved_output_path}")

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str,
        max_context_characters: int = 6000,
        max_new_tokens: int = 128,
    ) -> None:
        if max_context_characters < 1:
            raise ValueError(
                "max_context_characters must be greater than or equal to 1"
            )
        if max_new_tokens < 1:
            raise ValueError(
                "max_new_tokens must be greater than or equal to 1"
            )

        project_root = Path.cwd().resolve()
        results_path = resolve_from_project(
            project_root,
            student_search_results_path,
        )
        output_directory = resolve_from_project(
            project_root,
            save_directory,
        )

        with results_path.open("r", encoding="utf-8") as results_file:
            student_results = StudentSearchResults.model_validate_json(
                results_file.read()
            )

        if student_results.k < 0:
            raise ValueError("k must be greater than or equal to 0")

        answered_questions: list[MinimalAnswer] = []
        generator: QwenGenerator | None = None

        for result in tqdm(
            student_results.search_results,
            desc="Answering",
            unit="question",
            position=0,
        ):
            context = build_context(
                sources=result.retrieved_sources,
                project_root=project_root,
                max_context_characters=max_context_characters,
            )

            if context:
                if generator is None:
                    generator = QwenGenerator()

                prompt = build_grounded_prompt(
                    question=result.question,
                    context=context
                )
                answer_text = generator.generate(
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                )
            else:
                answer_text = (
                    "I don't have enough information in the retrieved sources."
                )

            answered_questions.append(
                MinimalAnswer(
                    question_id=result.question_id,
                    question=result.question,
                    retrieved_sources=result.retrieved_sources,
                    answer=answer_text,
                )
            )
        output = StudentSearchResultsAndAnswer(
            search_results=answered_questions,
            k=student_results.k,
        )

        output_directory.mkdir(parents=True, exist_ok=True)
        output_path = output_directory / results_path.name

        with output_path.open("w", encoding="utf-8") as output_file:
            output_file.write(output.model_dump_json(indent=2))

        print(f"Saved answers to {output_path}")
