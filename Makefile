MODULE := src
VENV_DIR := .venv
ARGS ?=

MYPY_FLAGS_BASE := --exclude '(\.venv|data|evaluator)' --no-color-output
MYPY_FLAGS_STANDARD := $(MYPY_FLAGS_BASE) \
	--warn-return-any \
	--warn-unused-ignores \
	--ignore-missing-imports \
	--disallow-untyped-defs \
	--check-untyped-defs
MYPY_FLAGS_STRICT := $(MYPY_FLAGS_BASE) --strict
MYPY_FLAGS ?= $(MYPY_FLAGS_STANDARD)

.PHONY: install run debug clean lint lint-strict

install:
	@command -v uv >/dev/null 2>&1 || { \
		echo "uv is required. Install it from https://docs.astral.sh/uv/." >&2; \
		exit 1; \
	}
	uv sync --color never

run:
	uv run python -m $(MODULE) $(ARGS)

debug:
	uv run python -m pdb -m $(MODULE) $(ARGS)

clean:
	find . \( -path "./$(VENV_DIR)" -o -path "./.git" -o -path "./data" -o -path "./evaluator" \) -prune -o \
		\( -name "__pycache__" -o -name ".mypy_cache" -o -name ".ruff_cache" -o -name ".pytest_cache" -o -name "*.egg-info" \) \
		-type d -prune -exec rm -rf {} +

lint:
	uv run flake8 . --isolated --exclude "$(VENV_DIR),data,evaluator" --color never
	uv run mypy . $(MYPY_FLAGS)

lint-strict: MYPY_FLAGS = $(MYPY_FLAGS_STRICT)
lint-strict: lint
