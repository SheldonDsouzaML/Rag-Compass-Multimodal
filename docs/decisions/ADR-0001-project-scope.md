# ADR-0001: Project Scope and Product Identity

- **Status:** Accepted
- **Date:** 2026-12-15
- **Decision owner:** Project maintainer

## Context

The project is inspired by PreQRAG and aims to become a general-purpose multimodal RAG system. It must be buildable without dedicated physical hardware and should support local and hosted inference.

## Decision

Build a general-purpose multimodal knowledge assistant with initial support for text, images/diagrams, tables, and charts.

Support local and cloud model providers through adapter interfaces. Defer audio and video until the initial modalities have tested, measurable support.

Prioritize research reproducibility and evidence provenance over breadth of UI features.

## Consequences

Positive:
- Broad applicability across document domains.
- Clear path for research baselines and ablations.
- Users can choose local or cloud inference.

Trade-offs:
- More complex ingestion and retrieval than text-only RAG.
- Local inference may have reduced capability on constrained hardware.
- Modality extraction quality becomes a major source of error and must be evaluated.
