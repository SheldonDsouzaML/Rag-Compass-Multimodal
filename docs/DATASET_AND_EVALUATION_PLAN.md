# Dataset and Evaluation Plan

## 1. Purpose

Evaluate ingestion, retrieval, cross-modal evidence coverage, answer grounding, routing, abstention, and system cost. Never report benchmark results without dataset version, split, model, prompts, retrieval configuration, and software revision.

## 2. Candidate public datasets

| Dataset | Main capability | Planned use |
|---|---|---|
| DocVQA | Document visual QA | Document understanding |
| ChartQA | Chart understanding and reasoning | Chart retrieval and numerical QA |
| TAT-QA | Table + text reasoning | Table extraction and reasoning |
| ViDoRe | Visual document retrieval | Page/visual retrieval |
| MMDocRAG | Multimodal document retrieval and QA | Cross-page/cross-modal evidence |
| UniDoc-Bench | Document-centric multimodal evaluation | Modality comparison and generalization |

Before use, verify official source/version, licence and terms, redistribution permissions, split definitions, annotations, dataset overlap, and compute requirements. Do not commit benchmark contents or source PDFs unless redistribution is permitted; prefer manifests and acquisition instructions.

## 3. Internal benchmark: RC-CMES

Working name: **RAG-Compass Cross-Modal Evaluation Set**.

Planning target: 300–500 questions over 50–100 documents. This is a target, not an existing dataset.

Categories:
- text-only;
- image/diagram-dependent;
- table-dependent;
- chart-dependent;
- cross-modal;
- multi-document comparison;
- conflicting evidence;
- insufficient evidence / abstention.

Each record should contain question_id, document_ids and versions, question text, expected answer/rubric, required evidence element IDs, required modalities, page references, sub-questions and coverage requirements, expected abstention, annotation notes, and reviewer status.

Use two-pass annotation and adjudication for ambiguous cases. Split by source document, not only by question, to reduce leakage.

## 4. Baseline configurations

- **E0:** Text-only dense + lexical RAG.
- **E1:** PreQRAG-inspired text baseline (classification, rewrite/decomposition, hybrid retrieval, reranking).
- **E2:** Conventional multimodal RAG with fixed plan.
- **E3:** Adaptive multimodal retrieval without evidence verification.
- **E4:** Full RAG-Compass.

Use the same generator and comparable context/token budgets where possible. Record unavoidable differences.

## 5. Metrics

### Retrieval
Recall@K, Precision@K, MRR, nDCG@K, required-evidence recall, modality coverage.

### Planning
Question category macro-F1, required-modality precision/recall/F1, decomposition coverage, unnecessary retrieval rate.

### Answer quality and grounding
Correctness, completeness, faithfulness, claim support rate, citation precision, citation recall, source/page/element resolution accuracy.

### Abstention
Abstention precision/recall, correct abstention on insufficient-evidence questions, unsafe answer rate on insufficient-evidence queries.

### Systems
Ingestion time per page, retrieval latency, end-to-end latency, throughput, peak memory, token consumption, cost per query.

Human-reviewed labels are required for a meaningful sample. LLM-as-judge may assist but is not ground truth; calibrate it against human ratings.

## 6. Ablations

- No question classifier/router.
- No query decomposition.
- No visual retrieval.
- No table-specific processing.
- No chart-specific processing.
- No relationship expansion.
- No iterative retrieval.
- No evidence verification.
- Fixed versus adaptive candidate/context budgets.

## 7. Experimental controls

- Freeze test splits before tuning.
- Split by source document.
- Prevent source and question leakage across splits.
- Match generator and prompt across baselines where feasible.
- Match retrieval budgets and report context sizes.
- Repeat stochastic experiments.
- Report variability or confidence intervals.
- Record seeds, versions, prompts, and parameters.
- Report quality, latency, and cost together.

## 8. Experiment report template

Every report must include research question/hypothesis, dataset/split, system configuration and Git commit, model/parser versions, metrics and uncertainty, error analysis, latency/cost, limitations, and whether the hypothesis was supported.
