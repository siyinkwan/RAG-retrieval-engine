from tqdm import tqdm

from src.lexical import retrieve
from src.models import (RagDataset, LexicalIndex,
                        StudentSearchResults, MinimalSearchResults)


def search_rag_dataset(
        dataset: RagDataset,
        index: LexicalIndex,
        k: int,
) -> StudentSearchResults:

    if k < 0:
        raise ValueError("k must be greater than or equal to 0")

    search_results: list[MinimalSearchResults] = []

    for question in tqdm(
        dataset.rag_questions,
        desc="Searching",
        unit="question",
    ):
        sources = retrieve(question.question, index, k=k)

        search_results.append(
            MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=sources,
            )
        )

    return StudentSearchResults(search_results=search_results,
                                k=k,
                                )
