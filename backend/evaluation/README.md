# Retrieval evaluation data

The evaluation tools expect a UTF-8 JSON Lines file. Each non-empty line represents one question:

```json
{"question":"Which method is used for parameter optimization?","document_ids":["document-uuid"],"relevant_chunk_ids":["gold-chunk-uuid"],"gold_scope":"single_document","gold_complexity":"single_hop"}
```

Required fields:
- `question`: question grounded in the indexed corpus.
- `relevant_chunk_ids`: one or more manually verified relevant chunk IDs.

Optional fields:
- `document_ids`: restrict retrieval to selected indexed documents.
- `gold_scope`: manually labelled `single_document` or `multi_document` scope.
- `gold_complexity`: manually labelled `single_hop` or `multi_hop` complexity.

Chunk IDs are returned by the retrieval API. Build labels by reviewing source pages and actual indexed chunks; do not infer gold evidence from model output alone. Classification labels must be assigned by a human reviewer independently of the planner.

## M1 baseline

Run from `backend/`:

```bash
python scripts/evaluate_retrieval.py --dataset evaluation/my_queries.jsonl --top-k 5
```

This evaluates the original single-query hybrid BM25+dense retriever.

## Paired M1 vs M2 experiment

```bash
python scripts/evaluate_adaptive.py \
  --dataset evaluation/my_queries.jsonl \
  --top-k 5 \
  --candidate-limit 100
```

Both systems use the same indexed corpus, gold chunk IDs, embedding model, and top-K metric cutoff. M1 executes one query and returns its full candidate pool (up to `candidate-limit`) before metrics are cut at top-K; M2 executes the planner's bounded query variants, retrieves up to `candidate-limit` candidates per variant, and fuses their ranked lists. This is a quality-versus-compute comparison, not an equal-compute comparison: M2 can inspect more total candidates and performs more retrieval calls. The report exposes retrieval-call counts and latency so that extra work is visible. It also includes per-query metrics, macro averages, metric deltas, and optional classification accuracy when human labels are supplied.

Latency is a local measurement and can be noisy. Run repeated trials under the same machine/load conditions before comparing it. This first harness compares the M1 hybrid baseline to the M2 rule-based planner; it does not yet compare reranking or LLM planning.

Do not report meaningful benchmark performance from a tiny or unreviewed sample. Record dataset version, document-level split, model, parameters, and Git commit with each run. Never commit source documents or dataset records unless their licence permits redistribution.
