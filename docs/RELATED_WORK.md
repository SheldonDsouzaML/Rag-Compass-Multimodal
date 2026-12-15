# Related Work Review

**Status:** Initial reading list; not a systematic or exhaustive review.

## Foundational paper

### PreQRAG — Classify and Rewrite for Enhanced RAG
Martinez, Damian; Riano, Catalina; Fang, Hui. SIGIR 2025 LiveRAG Challenge paper. arXiv:2506.17493.

Study question classification into single/multi-document questions, sparse/dense rewriting and decomposition, hybrid retrieval, reranking, and grounded generation. Use as a labelled inspired baseline. Do not claim exact reproduction without the complete experimental environment and data.

## Multimodal RAG and document understanding

- **Ask in Any Modality (ACL 2025):** Multimodal RAG tasks, architectures, evaluation, and open challenges.
- **MMDocRAG (NeurIPS 2025):** Long multimodal documents, cross-page reasoning, and multi-modal evidence chains.
- **UniDoc-Bench (2025):** Document-centric multimodal retrieval and modality evaluation.
- **MMLongBench-Doc:** Long-document multimodal understanding and evidence retrieval.
- **ViDoRe:** Visual document retrieval approaches and benchmarks.
- **ColPali:** Late-interaction visual document retrieval and page-image representations.

## Literature-review procedure

For every paper record:
- full citation and publication status;
- task and problem definition;
- modalities and data representation;
- retrieval/ranking architecture;
- generator and model dependencies;
- datasets and splits;
- metrics and key results as reported;
- limitations acknowledged by authors;
- reproducibility, licence, and access;
- relevance to RAG-Compass;
- overlap with proposed contributions.

Search before making novelty claims. Distinguish peer-reviewed papers, preprints, benchmarks, and software releases. Record search date and queries.

## Novelty comparison questions

1. Which systems already perform question-conditioned modality routing?
2. Which systems use dynamic query planning across text, visual, table, and chart retrieval?
3. How do systems represent relationships between document elements?
4. Which systems perform evidence sufficiency checks and bounded iterative retrieval?
5. How do existing benchmarks score claim-level cross-modal provenance?
6. What is the precise differentiator after the review?
