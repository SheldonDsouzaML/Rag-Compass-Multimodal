# Contributing

Thank you for your interest in RAG-Compass Multimodal.

## Current status

The repository is at M0: research specification and architecture planning. Executable application code has not yet been added.

## Principles

- Do not claim unmeasured performance improvements.
- Preserve document provenance for all evidence.
- Add tests for new behavior.
- Keep model providers replaceable.
- Make retrieval plans and experiments reproducible.
- Do not commit credentials, private documents, model weights, or datasets without permission.
- Document material architecture changes as ADRs in `docs/decisions/`.

## Proposed workflow

1. Open or select an issue describing the work.
2. Keep changes scoped to one module or milestone.
3. Add/update tests and documentation.
4. Run formatting, linting, unit tests, and relevant integration tests.
5. Record experiment configuration and results when changing retrieval behavior.
6. Open a pull request with rationale, validation, and known limitations.

## Research integrity

Report negative and inconclusive results. Distinguish public benchmark results from internal measurements. Cite datasets and papers, follow licences, and avoid data leakage between source-document splits.
