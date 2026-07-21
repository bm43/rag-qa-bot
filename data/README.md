# Data

Git-ignored (except these placeholders). Layout:

| Dir | Contents |
|-----|----------|
| `raw/` | Source device docs, technician reports (PDF/txt/docx), schematic images. |
| `processed/` | Parsed + chunked corpus produced by `run_ingest.py`. |
| `annotations/` | Query labels — `train.jsonl`, `eval.jsonl`. One row per query. |
| `index/` | Built FAISS/BM25 index artifacts from `run_build_index.py`. |

### Annotation format (`annotations/*.jsonl`)
```json
{"query": "torque spec for the M6 mount bolt on pump A12", "positive_chunk_id": "doc42::c3", "negative_chunk_ids": ["doc42::c9", "doc17::c1"]}
```
- `negative_chunk_ids` may be empty for pair-only annotation; hard negatives are then
  mined automatically during training.
