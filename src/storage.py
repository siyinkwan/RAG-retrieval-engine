from pathlib import Path

from src.models import LexicalIndex

def save_index(index: LexicalIndex, index_path: Path) -> None:

    serialized = index.model_dump_json()
    index_path.parent.mkdir(parents=True, exist_ok=True)

    with index_path.open("w", encoding="utf-8") as index_file:
        index_file.write(serialized)


def load_index(index_path: Path) -> LexicalIndex:

    with index_path.open("r", encoding="utf-8") as index_file:
        serialized = index_file.read()

    index: LexicalIndex = LexicalIndex.model_validate_json(serialized)
    return index
