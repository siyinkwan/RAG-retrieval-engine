from src.models import (
    AnsweredQuestion,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)


def spans_iou(
        first: MinimalSource,
        second: MinimalSource,
) -> float:

    intersection_start = max(
        first.first_character_index,
        second.first_character_index,
    )
    intersection_end = min(
        first.last_character_index,
        second.last_character_index,
    )
    intersection = max(0, intersection_end - intersection_start)

    first_length = (
        first.last_character_index - first.first_character_index
    )
    second_length = (
        second.last_character_index - second.first_character_index
    )
    union = first_length + second_length - intersection

    return intersection / union


def sources_match(
    student_source: MinimalSource,
    gold_source: MinimalSource,
    minimum_iou: float = 0.05,
) -> bool:

    return (
        student_source.file_path == gold_source.file_path
        and spans_iou(student_source, gold_source) >= minimum_iou
    )


def recall_at_k(
        student_result: MinimalSearchResults,
        gold_question: AnsweredQuestion,
        k: int,
) -> float:

    if k < 0:
        raise ValueError("k must be greater than or equal to 0")

    if student_result.question_id != gold_question.question_id:
        raise ValueError("Student and ground-truth question IDs differ")

    if not gold_question.sources:
        return 0.0

    top_sources = student_result.retrieved_sources[:k]
    found_sources = 0

    for gold_source in gold_question.sources:
        if any(
            sources_match(student_source, gold_source)
            for student_source in top_sources
        ):
            found_sources += 1

    return found_sources / len(gold_question.sources)


def dataset_recall_at_k(
    student_results: StudentSearchResults,
    ground_truth: RagDataset,
    k: int,
) -> float:

    if k < 0:
        raise ValueError("k must be greater than or equal to 0")

    gold_by_id: dict[str, AnsweredQuestion] = {}

    for question in ground_truth.rag_questions:
        if not isinstance(question, AnsweredQuestion):
            raise ValueError(
                "Ground-truth dataset contains an unanswered question"
            )

        if question.question_id in gold_by_id:
            raise ValueError(
                f"Duplicate ground-truth ID: {question.question_id}"
            )

        gold_by_id[question.question_id] = question

    student_by_id: dict[str, MinimalSearchResults] = {}

    for result in student_results.search_results:
        if result.question_id in student_by_id:
            raise ValueError(
                f"Duplicate student result ID: {result.question_id}"
            )

        student_by_id[result.question_id] = result

    gold_ids = set(gold_by_id)
    student_ids = set(student_by_id)

    if gold_ids != student_ids:
        missing_ids = gold_ids - student_ids
        extra_ids = student_ids - gold_ids

        raise ValueError(
            "Student and ground-truth question IDs differ: "
            f"missing={len(missing_ids)}, extra={len(extra_ids)}"
        )

    if not gold_by_id:
        return 0.0

    total_recall = sum(
        recall_at_k(
            student_by_id[question_id],
            gold_question,
            k,
        )
        for question_id, gold_question in gold_by_id.items()
    )

    return total_recall / len(gold_by_id)
