# Research Specification

**Working title:** RAG-Compass Multimodal: Adaptive Multimodal Retrieval, Reasoning, and Evidence Intelligence.

## 1. Problem statement

Text-centric RAG can underrepresent information encoded in document layout, diagrams, images, tables, and charts. Complex questions may require evidence across pages, modalities, or documents. Fixed retrieval plans can retrieve redundant evidence, miss required modalities, or generate answers despite incomplete support.

This project investigates adaptive retrieval planning based on question characteristics and required evidence, relationship-preserving representations of document elements, and evidence sufficiency evaluation before generation.

## 2. Research aim

Design, implement, and evaluate a general-purpose multimodal RAG system that retrieves and reasons over text, images/diagrams, tables, and charts, while preserving source provenance and supporting local and cloud inference.

## 3. Research objectives

- **RO1:** Build layout-aware ingestion for supported document formats.
- **RO2:** Represent document elements with modality, page, location, and relationship metadata.
- **RO3:** Develop question classification and modality requirement prediction.
- **RO4:** Implement adaptive query rewriting, decomposition, and retrieval planning.
- **RO5:** Implement modality-specific retrieval and candidate fusion.
- **RO6:** Evaluate evidence coverage and sufficiency, with bounded iterative retrieval.
- **RO7:** Generate answers with claim-level source provenance and abstention.
- **RO8:** Compare against conventional text and multimodal RAG baselines.

## 4. Research questions and hypotheses

### RQ1
Does question-aware modality routing improve evidence retrieval efficiency without reducing answer quality?

**H1:** Routing can reduce unnecessary retrieval work while maintaining or improving evidence coverage.

### RQ2
Does dynamic decomposition improve retrieval on multi-page and cross-modal questions?

**H2:** Decomposition improves recall of required evidence on complex questions.

### RQ3
Does multimodal retrieval improve answer completeness and correctness over text-only retrieval?

**H3:** Relevant visual/table/chart evidence improves performance when a question requires those modalities.

### RQ4
Does evidence sufficiency evaluation with bounded iterative retrieval reduce unsupported or incomplete answers?

**H4:** Verification and retrieval retries improve evidence support, with measurable latency/cost trade-offs.

### RQ5
What quality-cost trade-offs result from the proposed architecture?

**H5:** Some adaptive components may improve quality but increase latency or cost; the objective is to characterize and optimize the trade-off.

### RQ6
Does preserving relationships between page elements improve cross-modal QA?

**H6:** Relationship-aware evidence selection improves required-evidence coverage compared with independently retrieved elements.

Hypotheses are empirical and may be rejected.

## 5. Proposed contributions

1. **Question-conditioned modality routing:** Predict evidence modalities required by a query.
2. **Adaptive query planning:** Select rewriting, decomposition, parallel retrieval, or bounded iterative retrieval.
3. **Relationship-preserving evidence representation:** Link related text, figures, tables, charts, and source locations.
4. **Evidence-sufficiency-driven retrieval:** Detect missing coverage or conflicting evidence and decide whether to retrieve again or abstain.
5. **Claim-to-evidence provenance:** Associate answer claims with source document, page, element ID, and location.

These are proposed contributions. Do not assert global novelty until a current related-work review is complete.

## 6. Research foundation and scope

Primary inspiration: Martinez, Riano, and Fang (2025), *PreQRAG – Classify and Rewrite for Enhanced RAG*, SIGIR 2025 LiveRAG Challenge paper, arXiv:2506.17493.

PreQRAG describes question classification (single-document versus multi-document), rewriting/decomposition, sparse and dense retrieval, hybrid candidate merging, reranking, and generation. RAG-Compass will implement a clearly labelled inspired baseline before testing multimodal extensions. It will not claim exact reproduction of the original challenge environment or results.

Initial modalities: text, images/diagrams, tables, charts. Audio/video are deferred.

## 7. Experimental baselines

- **E0:** Conventional text-only RAG.
- **E1:** PreQRAG-inspired text RAG.
- **E2:** Conventional multimodal RAG.
- **E3:** Adaptive multimodal RAG without evidence verification.
- **E4:** Full proposed architecture.

Keep model, prompt, corpus, retrieval budget, and generation settings controlled wherever feasible. Document unavoidable differences.

## 8. Evaluation

**Retrieval:** Recall@K, Precision@K, MRR, nDCG@K, required-evidence recall, modality coverage.

**Generation and grounding:** Correctness, completeness, faithfulness, citation precision/recall, claim support.

**Routing and planning:** Classification macro-F1, modality prediction F1, decomposition coverage, unnecessary retrieval rate.

**Abstention:** Abstention precision/recall and correctness on insufficient-evidence queries.

**Systems:** Ingestion time, retrieval latency, end-to-end latency, throughput, memory, token use, and cost.

Use human-reviewed labels for meaningful samples. LLM-as-judge can assist but is not ground truth.

## 9. Ablation plan

- Remove question classifier/router.
- Remove query decomposition.
- Remove visual retrieval.
- Remove table/chart processing.
- Remove relationship-aware evidence representation.
- Remove iterative retrieval.
- Remove evidence verification.
- Compare fixed versus adaptive candidate/context budgets.

Record configuration and dataset split for every run.

## 10. Validity and reproducibility

- Split by source document to reduce leakage.
- Freeze test sets before final comparisons.
- Version datasets and model configurations.
- Record prompts, software versions, seeds, and retrieval parameters.
- Run repeated experiments where stochasticity is relevant.
- Report variability or confidence intervals.
- Include negative results, limitations, latency, and cost.
- Check dataset licences and terms before use or redistribution.

## 11. Risks

OCR/layout errors can contaminate downstream results; benchmark questions may undersample cross-modal reasoning; models may use prior knowledge instead of evidence; vision models may hallucinate; automated evaluators can be inconsistent; adaptive planning may increase latency/cost; dataset terms may limit reproducibility.

Mitigate with gold evidence annotations, controlled baselines, manual audits, bounded retries, cost logging, and dataset governance.
