# Domain-Specific QA Bot Implementation Demo — Fine-Tuned Retrieval over Product Manuals

A retrieval-augmented QA system over **209 product manuals (10,010 pages)** from 27
consumer-electronics brands. The point of the project is not that it does RAG — it is that
the retriever is **fine-tuned on in-domain data and measured against a zero-shot
baseline** on a held-out test split.

> **Results, methodology, and limitations are below. Every number is reproducible with the
> commands given, and is generated from `results/results.jsonl` rather than transcribed.**

---

## Results

Fine-tuning `bge-small-en-v1.5` for **one epoch** on 15,613 in-domain query-positive pairs
with mined hard negatives:

| Configuration | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@10 |
|---|---|---|---|---|---|
| bge-small zero-shot | 0.2744 | 0.4767 | 0.5574 | 0.3703 | 0.4088 |
| **bge-small fine-tuned** | **0.3230** | **0.5305** | **0.6039** | **0.4188** | **0.4569** |
| *relative gain* | *+17.7%* | *+11.3%* | *+8.3%* | *+13.1%* | *+11.8%* |

**Setup.** 3,870 held-out test queries retrieved against all 10,025 indexed chunks, one
correct chunk per query. Random-chance Recall@1 is ~0.0001. Train (15,613) / val (2,222) /
test (3,870) query splits are PM209's own — no query seen in training appears in the test
set. Both rows use identical corpus, eval code, and metrics; the only variable is the
encoder checkpoint.

**Reading the result.** The gain is largest at Recall@1 (+17.7%) and narrows toward
Recall@10 (+8.3%). That pattern is the signature of *better ordering* rather than a wider
net — fine-tuning pulled correct chunks to the top of the ranking, which is what matters
when only the top few passages fit in a generator's context window. Training loss fell
1.68 → 0.99 under a warmup-then-decay schedule.

Regenerate this table from recorded runs with `python scripts/make_results_table.py`;
it reads `results/results.jsonl`, so the published numbers cannot drift from what was
actually measured.

### Adding the cross-encoder reranker

Same 400 test queries, same fine-tuned index — the only variable is whether the top-50
dense candidates are re-scored by the cross-encoder before the top-10 are kept:

| Stage | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|
| dense only | 0.2450 | 0.4600 | 0.5325 | 0.3422 |
| **+ reranker** | **0.4075** | **0.6175** | **0.6775** | **0.4981** |
| *relative gain* | *+66%* | *+34%* | *+27%* | *+46%* |

The reranker recovers documents the bi-encoder ranked 11–50, which is exactly what a
second stage is for: the bi-encoder compresses each chunk into one vector, while the
cross-encoder reads query and chunk jointly. Note the caveat in Limitations — most of
this lift comes from the pretrained MS MARCO base, not from the demo-scale fine-tune.

---

## Dataset

[PM209 / MPMQA](https://github.com/AIM3-RUC/MPMQA) (AAAI 2023), Apache-2.0.

| | |
|---|---|
| Manuals | 209, from 27 brands |
| Pages | 10,018 (10,010 with extractable text) |
| QA pairs | 22,021, each linked to the answer's source *regions* |
| Region types | Text, Title, Table, Product Image, illustration, graphic |

PM209 ships pages as **JPEG images with pre-extracted per-region OCR**, plus QA pairs
annotated with the regions each answer came from. It does **not** ship retrieval triplets —
deriving those is part of this project.

## Pipeline

```
PM209 jsonl ─▶ load_pm209() ─▶ Document (page) ─▶ chunk_pm209_document() ─▶ Chunk
                    │                                                        │
             table reconstruction                                     documents.jsonl
             reading-order sort                                       chunks.jsonl
                                                                             │
                              ┌──────────────────────────────────────────────┘
                              ▼
                 embed (BGE) ─▶ vector index ─▶ retrieve ─▶ rerank ─▶ generate
```

### Ingestion decisions that mattered

**Tables are reconstructed geometrically.** PM209's `Table` regions are empty containers —
the cell text lives in separate `Text` regions positioned inside the table's bounding box.
Naive reading-order flattening destroys the row association, turning a screw-spec table
into a list of disconnected values:

```
before:  Base cover / Palm-rest assembly / M2.5x13 / 6      (4 unrelated lines)
after:   Base cover | Palm-rest assembly | M2.5x13 | 6      (1 row, association intact)
```

Rows are grouped by **vertical box overlap**, not by rounding y-coordinates into fixed
bins. Fixed binning splits cells that sit 5 px apart whenever they straddle a bucket edge,
and cell heights vary 2x within a single row — see `_pm209_group_rows`.

**The page is the retrieval unit.** Regions average 13 words ("English", "SAFETY
INFORMATION") — too small to embed meaningfully. Pages average 242 words. Chunking splits
only *between* emit units, so a reconstructed table row is never cut in half.

**Labels are an exact join, not a heuristic.** Each chunk records the region ids it
contains, so a QA pair's `answer.relevant` region ids resolve directly to a chunk:

```
question ─▶ answer.relevant (region ids) ─▶ chunk containing them
```
21,705 of 22,021 QA pairs (98.6%) convert cleanly. Dropped: 312 whose answers came from
image/table regions with no OCR text (unanswerable by text retrieval), 3 with empty
questions, 1 spanning two chunks.

### Training

The bi-encoder is fine-tuned with **InfoNCE**: in-batch negatives plus **mined hard
negatives**. Negatives are mined from the base model's own top-50 results — the chunks it
already finds confusing are exactly the error surface worth correcting.

Mining guards against **false negatives**: PM209 manuals repeat near-identical boilerplate
(safety notices, regulatory text) across pages, so top hits often include chunks that are
legitimately relevant but aren't the labelled positive. Candidates scoring within `margin`
of the positive are skipped rather than taught as negatives.

## Reproduce

```bash
python -m venv .venv && ./.venv/bin/pip install -e .

# 1. Download PM209 into data/raw/PM209  (Apache-2.0, ~1.3 GB zip)
#    https://github.com/AIM3-RUC/MPMQA

# 2. Ingest: pages -> chunks
./.venv/bin/python scripts/run_ingest.py --config configs/data.yaml

# 3. Derive retrieval labels from the QA annotations
./.venv/bin/python scripts/run_annotate.py --config configs/data.yaml

# 4. Index with the base model
./.venv/bin/python -c "from rag_qa.index.build_index import build; \
    build('data/processed','data/index-small','BAAI/bge-small-en-v1.5')"

# 5. Baseline
./.venv/bin/python scripts/run_eval.py --split test \
    --embedder BAAI/bge-small-en-v1.5 --index data/index-small --tag "bge-small zero-shot"

# 6. Fine-tune, re-index, re-evaluate
./.venv/bin/python scripts/run_train.py --config configs/train_embedder.yaml
./.venv/bin/python -c "from rag_qa.index.build_index import build; \
    build('data/processed','data/index-small-ft','checkpoints/bge-small-pm209')"
./.venv/bin/python scripts/run_eval.py --split test \
    --embedder checkpoints/bge-small-pm209 --index data/index-small-ft --tag "bge-small fine-tuned"

./.venv/bin/python scripts/make_results_table.py      # regenerate the table above

# 7. Cross-encoder reranker (demo scale: 300 queries, 1 epoch)
./.venv/bin/python scripts/run_train.py --config configs/train_reranker.yaml \
    --retriever checkpoints/bge-small-pm209 --index data/index-small
./.venv/bin/python scripts/run_eval.py --split test --limit 400 \
    --embedder checkpoints/bge-small-pm209 --index data/index-small-ft \
    --reranker checkpoints/reranker-pm209 --tag "ft + reranker"

# 8. Multimodal: CLIP over page images (demo scale: 128 pairs, 1 epoch)
./.venv/bin/python scripts/run_train.py --config configs/train_clip.yaml
./.venv/bin/python scripts/run_build_image_index.py --max-images 400
```

## Remote GPU training

Training defaults to local CPU. Pass `--remote` to offload to a GPU on [Modal](https://modal.com)
over its API — it ships the local processed data up, trains on the GPU, and returns the checkpoint.
`--fraction` (0–1) controls how much of the training data to use.

```bash
./.venv/bin/pip install -e '.[remote]'
modal token new                                   # one-time auth (token lives in ~/.modal.toml)

./.venv/bin/python scripts/run_train.py --config configs/train_embedder.yaml \
    --remote --fraction 0.1 --gpu A10G
```

`--remote` is opt-in; without it, and without a Modal account, everything else runs unchanged.

## Publishing a checkpoint

```bash
./.venv/bin/python scripts/publish_checkpoint.py \
    checkpoints/bge-small-pm209 <user>/bge-small-pm209 --dry-run   # writes the model card
./.venv/bin/python scripts/publish_checkpoint.py \
    checkpoints/bge-small-pm209 <user>/bge-small-pm209             # uploads to the Hub
```

Checkpoints are git-ignored (128 MB, above GitHub's file limit), so the Hub is how a
reader reproduces the numbers without re-running training.

## Serving

```bash
./.venv/bin/python scripts/run_serve.py --config configs/inference.yaml
```
| Endpoint | Needs API key | Status |
|---|---|---|
| `POST /search` | no | dense retrieval + cross-encoder rerank |
| `POST /images` | no | CLIP image retrieval over page images |
| `POST /ask` | yes | full RAG with citations |

Split deliberately: retrieval is the verified part of this system and stays usable without
a key.

## Engineering notes

**`faiss-cpu` and `torch` cannot share a process on macOS.** Both link their own
`libomp.dylib`; importing both raises `OMP: Error #15` and aborts. The documented
workaround (`KMP_DUPLICATE_LIB_OK=TRUE`) may "silently produce incorrect results" — not
acceptable in the component producing the headline metrics. The default backend is
therefore **exhaustive numpy search**, measured at **0.12 ms/query** over 10,025 × 1024
vectors. It is also *exact*, removing ANN recall loss as a confound. FAISS stays available
via `backend="faiss"` for corpora beyond ~10⁶ vectors.

## Limitations

- **Generation is unverified.** `generator.py`, `pipeline.py`, and `/ask` are implemented
  but were never executed — no `ANTHROPIC_API_KEY` was available. The retrieval stack is
  fully measured; the generation stage is not, and is not claimed to work.
- **Tables lose column headers on wrapped rows.** Reconstruction recovers row grouping, not
  a full grid model.
- **2,320 `Table` container regions carry no OCR text**, so table content is only
  recoverable through the cell regions inside them.
- **The reranker and CLIP stages are trained at demo scale, not to convergence.** The
  reranker saw 300 queries for one epoch; CLIP saw 128 image-text pairs for one epoch.
  Both are wired end-to-end and runnable, but the checkpoints exist to demonstrate the
  training and serving path, not to be competitive models. Production hyper-parameters
  are documented in `training/train_reranker.py` and `training/train_clip.py`.
- **The CLIP checkpoint is effectively uninformative.** Image-retrieval scores cluster in
  a ~0.005 band across unrelated pages, i.e. close to noise. 128 pairs for one epoch is
  nowhere near enough to adapt the joint space; contrastive training needs batch sizes in
  the thousands. The multimodal path is a demonstrated skeleton, not a working retriever.
- **Most of the reranker's lift comes from its pretrained base**, `ms-marco-MiniLM-L6-v2`,
  which is already trained for reranking. The 300-query fine-tune contributes little; the
  measured lift should be read as "adding a cross-encoder stage helps", not "my
  fine-tuning helped".
- **`microsoft/deberta-v3-base` diverges to NaN under `transformers` 5.x** — all 202
  parameters, within ~8 steps, at any tested learning rate. See the note in
  `training/train_reranker.py` for the controlled comparison that isolated it.
- **Fine-tuning used a single epoch with no hyper-parameter search**, so the reported gain
  is a floor rather than a tuned result.
- **`bge-small-en-v1.5` (33M), not BGE-M3 (568M).** Chosen so a full train-and-evaluate
  cycle was runnable on the available hardware; the method is model-agnostic.
- **`max_seq_len: 256` truncates longer pages** (chunks average ~315 tokens). Measured
  trade: seq 256 = 2.3 s/batch vs seq 384 = 3.6 s/batch on CPU, a 35% faster epoch.
- **Recall@10 is 0.60 for dense retrieval alone.** Adding the cross-encoder closes much of
  that gap (see the reranking table above), but ~32% of questions still miss.
- **Training runs on CPU by default.** MPS OOMs on this workload: unified memory fragments
  across iterations and climbs to the 20 GiB cap mid-epoch. CPU trains this model at
  ~2.3 s/batch off system RAM with no such ceiling. Override with `train.device: mps`.

## Layout

```
src/rag_qa/
  data/       ingest, chunking, annotation, hard-negative mining, datasets, storage
  models/     embedder (BGE bi-encoder), reranker (cross-encoder), multimodal (CLIP)
  training/   losses, trainer, per-model entrypoints (embedder, reranker, clip)
  eval/       retrieval metrics + evaluation harness
  index/      vector store, text index builder, CLIP image index
  inference/  retriever, generator, pipeline
  serving/    FastAPI app
scripts/      CLI entrypoints + publish_checkpoint.py
tests/        unit tests
```

## License

Code MIT. PM209 is Apache-2.0 and is not redistributed here.
