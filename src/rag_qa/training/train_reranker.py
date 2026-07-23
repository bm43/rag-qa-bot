"""Fine-tune a DeBERTaV3 cross-encoder to rerank the bi-encoder's top-k.

DEMO SCALE. configs/train_reranker.yaml caps training at a few hundred queries for one
epoch so the loop runs on a laptop. The checkpoint demonstrates the wiring; it is not
trained long enough to reliably beat the bi-encoder ordering it is meant to correct.

Production settings, given real hardware (this is what these knobs should be):

    training set    all 15,613 train queries x (1 positive + 8-16 mined negatives) =
                    ~150k-250k labelled pairs. Negative count matters more here than for
                    the bi-encoder: a cross-encoder sees each pair in isolation, so it
                    gets no in-batch negatives for free and must learn the decision
                    boundary purely from explicitly supplied hard negatives.
    batch_size      32-64 per GPU at seq_len 512. The cross-encoder concatenates query
                    and document, so memory scales with (batch x seq_len^2) and seq_len
                    cannot be trimmed the way it can for a bi-encoder -- truncating the
                    document is exactly what you are asking the model to read.
    epochs          2-3. More than that overfits: the model memorises which specific
                    chunks were labelled positive rather than learning relevance.
    lr              1e-5 to 2e-5 with cosine or linear decay, 10% warmup. DeBERTaV3 is
                    sensitive to lr; above ~3e-5 the disentangled attention destabilises.
    loss            binary cross-entropy on (query, doc) -> {0,1} is the simple baseline.
                    Listwise (localised contrastive estimation over the full candidate
                    list per query) consistently outperforms it, because ranking is a
                    relative judgement and pointwise BCE never sees the comparison.
    negatives       re-mine each epoch against the *current* bi-encoder, not once up
                    front. As the retriever improves, its top-k changes, and negatives
                    mined from the stale model stop matching what the reranker will
                    actually be asked to discriminate at serving time.
    precision       bf16, gradient checkpointing to fit seq_len 512 at useful batch size.
    top_k at serve  rerank 50-100 candidates, keep 5-10. Latency is linear in candidates
                    (each is a full forward pass), so this is the accuracy/latency dial.

Evaluation note: the number that matters is the *lift over the bi-encoder ordering* on
the same candidate set, not the absolute Recall@k. Run scripts/run_eval.py with and
without --reranker against the identical index to isolate it.

Base-model note: the default is cross-encoder/ms-marco-MiniLM-L6-v2, NOT
microsoft/deberta-v3-base. DeBERTaV3 diverges to NaN under transformers 5.x -- every
one of its 202 parameters becomes NaN within ~8 optimizer steps, at any learning rate
tested down to 2e-6, under both the legacy fit() API and CrossEncoderTrainer. Isolated
with a controlled comparison on identical data, args, and loss:

    cross-encoder/ms-marco-MiniLM-L6-v2   0/105 params NaN   ok
    distilroberta-base                    0/105 params NaN   ok
    microsoft/deberta-v3-base           202/202 params NaN   diverges

DeBERTa's disentangled attention is numerically fragile and something in the v5 stack
trips it. Reproduce with the three-model loop above. Pinning transformers<5 is the other
fix; the MiniLM cross-encoder was chosen instead because it is already pretrained on
MS MARCO for reranking, so it is a stronger starting point for this task anyway.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from sentence_transformers import InputExample
from torch.utils.data import DataLoader

from rag_qa.config import AppConfig
from rag_qa.data import store
from rag_qa.data.annotate import load_annotations
from rag_qa.data.hard_negatives import mine_hard_negatives
from rag_qa.index.vector_store import VectorStore
from rag_qa.inference.retriever import HybridRetriever
from rag_qa.models.embedder import Embedder
from rag_qa.models.reranker import Reranker

logger = logging.getLogger(__name__)


def _cached_negatives(path: Path, chunks_by_id: dict):
    if not path.exists():
        return None
    rows = json.loads(path.read_text(encoding="utf-8"))
    resolved = []
    for row in rows:
        chunks = [chunks_by_id[c] for c in row if c in chunks_by_id]
        if len(chunks) != len(row):
            return None
        resolved.append(chunks)
    return resolved


def run(
    cfg: AppConfig,
    retriever_path: str,
    index_dir: str,
    max_examples: int | None = None,
) -> str:
    if cfg.train is None:
        raise ValueError("config has no `train` section")

    chunks = store.read_chunks(cfg.paths.processed_dir)
    chunks_by_id = {c.chunk_id: c for c in chunks}
    examples = load_annotations(f"{cfg.paths.annotations_dir}/train.jsonl", chunks_by_id)

    limit = max_examples or cfg.train.max_train_samples
    if limit:
        examples = examples[:limit]

    cache = Path(cfg.paths.annotations_dir) / "train_mined.json"
    cached = _cached_negatives(cache, chunks_by_id)
    if cached and len(cached) >= len(examples):
        logger.info("reusing cached hard negatives from %s", cache)
        for example, negatives in zip(examples, cached):
            example.negatives = negatives[: cfg.train.num_hard_negatives]
    else:
        logger.info("mining negatives for %d examples", len(examples))
        embedder = Embedder.load(retriever_path, device=cfg.train.device)
        retriever = HybridRetriever(embedder, VectorStore.load(index_dir), hybrid_alpha=1.0)
        examples = mine_hard_negatives(
            examples, retriever, num_negatives=cfg.train.num_hard_negatives
        )
        del embedder, retriever

    train_samples = []
    for ex in examples:
        train_samples.append(InputExample(texts=[ex.query, ex.positive.text], label=1.0))
        for neg in ex.negatives:
            train_samples.append(InputExample(texts=[ex.query, neg.text], label=0.0))
    logger.info(
        "built %d labelled pairs from %d queries", len(train_samples), len(examples)
    )

    loader = DataLoader(train_samples, shuffle=True, batch_size=cfg.train.batch_size)
    reranker = Reranker(
        cfg.train.base_model,
        max_length=cfg.train.max_seq_len,
        device=cfg.train.device,
    )
    reranker.model.fit(
        train_dataloader=loader,
        epochs=cfg.train.epochs,
        warmup_steps=max(1, int(0.1 * len(loader) * cfg.train.epochs)),
        optimizer_params={"lr": cfg.train.lr},
        show_progress_bar=False,
    )

    # fit(output_path=...) is a no-op in sentence-transformers v5, so save explicitly
    # and verify the files landed rather than trusting the call.
    reranker.save(cfg.train.output_dir)
    written = list(Path(cfg.train.output_dir).glob("*"))
    if not written:
        raise RuntimeError(f"reranker save produced no files in {cfg.train.output_dir}")
    logger.info("saved reranker to %s (%d files)", cfg.train.output_dir, len(written))
    return cfg.train.output_dir
