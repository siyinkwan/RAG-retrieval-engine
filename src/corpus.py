from pathlib import Path


def discover_files(corpus_root: Path) -> list[Path]:
    """Return supported corpus files in deterministic order."""
    ...