import sys
import fire  # type: ignore[import-untyped]
from src.cli import RagCli


def main() -> None:
    try:
        fire.Fire(RagCli)
    except (OSError, UnicodeDecodeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
