from pathlib import Path
from src.models import RagDataset


def load_rag_dataset(dataset_path: Path) -> RagDataset:

    with dataset_path.open("r", encoding="utf-8") as dataset_file:
        serialized = dataset_file.read()

    dataset: RagDataset = RagDataset.model_validate_json(serialized)
    return dataset
