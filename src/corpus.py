from pathlib import Path
from src.models import SourceDocument

# corpus selection
SUPPORTED_EXTENSIONS = {".py", ".md", ".txt"}


def discover_files(corpus_root: Path) -> list[Path]:
    """Return supported corpus files in deterministic order."""
    if not corpus_root.exists():
        raise FileNotFoundError(
            f"Corpus root does not exist: {corpus_root}"
        )
    files: list[Path] = []

    for path in corpus_root.rglob("*"):
        if path.is_file() and path.suffix in SUPPORTED_EXTENSIONS:
            files.append(path)

    return sorted(files)


def read_source(file_path: Path) -> str:
    with file_path.open(
        mode="r",
        encoding="utf-8",
        newline="",
    ) as source_file:
        return source_file.read()


def load_document(
    file_path: Path,
    project_root: Path,
) -> SourceDocument:
    if not file_path.is_absolute() or not project_root.is_absolute():
        raise ValueError("file_path and project_root must be absolute")
    relative_path = file_path.relative_to(project_root)
    text = read_source(file_path)

    return SourceDocument(
        file_path=relative_path.as_posix(),
        text=text,
    )
