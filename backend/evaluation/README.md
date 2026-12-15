# Retrieval evaluation data

The evaluation CLI expects a UTF-8 JSON Lines file. Each non-empty line represents one question:

```json
{"question":"Which method is used for parameter optimization?","document_ids":["document-uuid"],"relevant_chunk_ids":["gold-chunk-uuid"]}
```

Fields:
- `question` (required): question grounded in the indexed corpus.
- `relevant_chunk_ids` (required): one or more manually verified relevant chunk IDs.
- `document_ids` (optional): restrict retrieval to selected indexed documents.

Chunk IDs are returned by the retrieval API. Build labels by reviewing source pages and the actual indexed chunks; do not infer gold evidence from model output alone.

Run from `backend/`:

```bash
python scripts/evaluate_retrieval.py --dataset evaluation/my_queries.jsonl --top-k 5
```

The script reports macro-averaged Recall@K, Precision@K, MRR, and nDCG@K. Precision@K uses K as the denominator, including when fewer than K results are returned.

Do not report meaningful benchmark performance from a tiny or unreviewed sample. Record the dataset version, document-level split, model, parameters, and Git commit with each run. Do not commit source documents or dataset records unless their licence permits redistribution.
