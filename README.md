*This project has been created as part of the 42 curriculum by sguan.*

# RAG Retrieval Engine

## Description

This project builds a retrieval-augmented generation (RAG) pipeline for the
vLLM 0.10.1 codebase. It indexes source files, retrieves relevant code or
documentation for a question, and can pass that evidence to the Qwen/Qwen3-0.6B
language model to generate a grounded answer.

The pipeline has four stages:

1. **Index:** discover supported files, split them into bounded chunks, and
   persist a lexical index.
2. **Retrieve:** rank chunks for a question with BM25 and return their source
   paths and character ranges.
3. **Augment:** reload the retrieved spans from the corpus and assemble a
   bounded context.
4. **Generate:** prompt Qwen with the question and context, then save the
   answer and citations in JSON.

Retrieval can also be evaluated independently of answer generation with
recall@k.

## Instructions

### Requirements

- Python 3.14 or newer, as specified by the current `pyproject.toml`.
- [`uv`](https://docs.astral.sh/uv/) for dependency and environment management.
- The supplied vLLM 0.10.1 corpus at `data/raw/vllm-0.10.1/`.
- For dataset search and evaluation, the question datasets under
  `data/datasets/`.
- For answer generation, enough disk space to download the default model
  (`Qwen/Qwen3-0.6B`) and a compatible PyTorch runtime. The generator uses CUDA
  when available and otherwise falls back to CPU.

The subject specifies Python 3.10 or newer; the current project configuration
is stricter and requires Python 3.14 or newer.

### Install

From the repository root:

```bash
make install
```

This runs `uv sync`. You can also install dependencies directly with
`uv sync`.

The corpus, datasets, generated index, and outputs are ignored by Git. Make
sure the supplied source corpus and datasets are available at the paths above;
do not commit generated indexes, model weights, or evaluation outputs.

### Makefile commands

The root `Makefile` provides shortcuts for common development tasks:

| Target | Action |
| --- | --- |
| `make install` | Install dependencies with `uv sync`. |
| `make run` | Start the CLI; pass a command with `ARGS`, for example `make run ARGS="index --max_chunk_size 2000"`. |
| `make debug` | Start the CLI under Python's `pdb` debugger; accepts the same `ARGS` variable. |
| `make clean` | Remove Python bytecode, linter/test caches, and egg-info directories, while leaving the venv and corpus untouched. |
| `make lint` | Run flake8 and the subject-required standard mypy checks. |
| `make lint-strict` | Run flake8 and `mypy . --strict`. |

The lint targets use `uv run` and expect `flake8` and `mypy` to be available in
the project environment; neither is included in the runtime dependencies.
Both targets exclude the virtual environment and supplied corpus/evaluator
files from linting. `lint-strict` reuses the standard lint target with mypy's
strict flags.

### Run the CLI

All commands use the Python Fire CLI:

```bash
uv run python -m src <command> [options]
```

Build the default index:

```bash
uv run python -m src index --max_chunk_size 2000
```

The default corpus is `data/raw/vllm-0.10.1/`, and the default index is
`data/processed/vllm_index.json`. Both paths can be overridden with
`--corpus_root` and `--index_path`.

Search a single question:

```bash
uv run python -m src search --query "How does vLLM load a LoRA adapter?" --k 5
```

By default, the result is written to
`data/output/search_results/single_query.json`.

Search a dataset and evaluate the results:

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions

uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

Use dataset-specific output directories to avoid overwriting results when
different datasets share a filename.

Generate an answer for one question:

```bash
uv run python -m src answer \
  --query "How does vLLM load a LoRA adapter?" \
  --k 5
```

Generate answers from an existing dataset search:

```bash
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

The `answer` command defaults to a maximum context size of 6,000 characters
and 128 generated tokens; both can be changed through CLI arguments. The
`answer_dataset` command loads the model on the first question with usable
context and reuses it for subsequent questions.

## System architecture

```mermaid
flowchart LR
    A[vLLM corpus] --> B[Discover .py, .md, .txt]
    B --> C[Python or text chunker]
    C --> D[BM25 postings index]
    D --> E[JSON index]
    F[Question] --> G[Tokenizer and BM25 ranking]
    E --> G
    G --> H[Ranked source paths and spans]
    H --> I[Context builder]
    I --> J[Grounded prompt]
    J --> K[Qwen/Qwen3-0.6B]
    H --> L[Search-results JSON]
    K --> M[Answer JSON]
```

Pydantic models validate the index, datasets, source references, and CLI
outputs. The index is persisted as JSON with chunk text, token postings,
document lengths, and the average document length. Search output records
`question_id`, `question`, `retrieved_sources`, and `k`; answer output adds the
generated answer.

Source paths are stored relative to the project root, and source locations use
half-open character ranges: `[first_character_index, last_character_index)`.
The context builder reads those exact spans from the corpus and labels each
source in the prompt. The prompt instructs the model to treat source text as
evidence rather than instructions, cite source numbers, and abstain if the
context does not answer the question.

## Chunking strategy

The indexer recursively discovers `.py`, `.md`, and `.txt` files under the
corpus root in sorted order. Other extensions are currently not indexed.

- **Python:** the chunker parses the module and uses top-level class,
  synchronous-function, and asynchronous-function definitions as preferred
  boundaries. Decorators are kept with their definitions. If parsing fails,
  the file falls back to paragraph-based segmentation.
- **Markdown and text:** the chunker groups text around blank-line paragraph
  boundaries.
- **Size limit:** adjacent spans are packed together where possible. Any span
  still longer than the configured maximum is split at a character boundary.
  The default and maximum source size are 2,000 characters.

Each chunk retains its original file path and character offsets. These offsets
allow retrieval results to identify the matching text without changing the
corpus path or returning a span longer than the subject's limit.

## Retrieval method

Retrieval uses Okapi BM25 with `k1 = 1.5` and `b = 0.75`. At indexing time,
the program stores term frequencies in postings lists and records each
chunk's token count. At query time, it scores chunks containing query terms,
applies inverse-document-frequency and document-length normalization, and
returns the highest-scoring source locations. Ties are resolved by chunk order
for deterministic results.

Tokenization lowercases terms and additionally splits camelCase and acronym
boundaries, which helps match identifiers such as `AsyncEngine` with their
component words. This remains a lexical method: it does not inherently find
paraphrases that share no query terms with the source.

## Performance analysis

The following measurements were collected locally using the included public
datasets, a freshly generated 2,000-character index, and the project's
`evaluate` command. They are local results, not official moulinette results;
private evaluation data may differ.

| Dataset | Questions | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Documentation | 100 | 58.00% | 75.00% | 84.00% | 89.00% |
| Code | 99 | 40.40% | 60.61% | 72.73% | 82.83% |

The subject's recall@5 targets are at least 80% for documentation and 50% for
code. Both targets were met on these public datasets: 84.00% and 72.73%,
respectively.

| Operation | Measured result |
| --- | --- |
| Full indexing | 27.45 seconds for 1,969 discovered files; 12,786 chunks produced and 0 files skipped |
| Dataset retrieval | 12.73 seconds combined for 199 questions (100 documentation and 99 code), including two CLI process starts |

The subject's indexing limit is 5 minutes, which this indexing run met. Its
retrieval target is 200 questions in at most 90 seconds; the measured run
covered 199 public questions, so this is not an exact 200-question benchmark.
Timings depend on the machine, corpus, and environment.

## Design decisions

- **BM25:** provides the required lexical baseline without requiring an
  embedding model during indexing or search.
- **Different chunk boundaries for code and prose:** definitions are useful
  units in Python, while blank-line paragraphs are a practical boundary for
  Markdown and text.
- **Explicit source spans:** exact paths and character ranges are part of the
  evaluation format, so chunks preserve offsets into the original files.
- **Pydantic and JSON:** typed validation makes stage boundaries explicit, and
  JSON keeps indexes and results inspectable and portable.
- **Grounded generation:** the model sees only the retrieved context selected
  by the context builder; it is asked to cite that evidence and abstain when
  it is insufficient.

## Challenges faced

- **Matching evaluation source locations:** a result only counts when its
  path matches and its character range overlaps the reference. The index
  therefore retains project-relative paths and original offsets rather than
  storing only copied text.
- **Keeping chunks within the strict limit:** structural boundaries can
  produce long spans, so the chunker packs nearby spans but still splits any
  oversized span at the configured character limit.
- **Balancing code and documentation retrieval:** identifiers are often
  written in camelCase or acronym-heavy forms. Tokenization adds component
  terms to improve lexical matching, but BM25 still has the limitation that
  purely semantic paraphrases may not match.
- **Separating retrieval quality from answer quality:** recall can be measured
  without loading a language model. Answer generation adds model-download,
  memory, and inference-time requirements, so it is kept as a separate CLI
  stage.

## Resources

- [Project subject](./rag_against_the_machine.pdf)
- [vLLM 0.10.1 source repository](https://github.com/vllm-project/vllm/tree/v0.10.1)
- [Okapi BM25 overview](https://nlp.stanford.edu/IR-book/html/htmledition/okapi-bm25-a-non-binary-model-1.html)
- [Python `ast` documentation](https://docs.python.org/3/library/ast.html)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [Python Fire](https://github.com/google/python-fire)
- [Qwen/Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Transformers documentation](https://huggingface.co/docs/transformers/)
- [uv documentation](https://docs.astral.sh/uv/)

AI assistance was used to review the existing CLI and implementation, and to
draft and cross-check this README against the source code and project subject.
The benchmark figures above were obtained by running the project's indexing,
search, and evaluation commands; they were not generated by AI.

## Notes

Replace `[YOUR_42_LOGIN]` in the first line with the project author's 42 login
before submission. The current `pyproject.toml` requires Python 3.14 or newer,
which is stricter than the subject's stated Python 3.10+ baseline.