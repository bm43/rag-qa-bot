"""Hard-negative mining.

Turns query-positive *pairs* into query-positive-*negative triplets* by retrieving top
candidates with the current embedder and keeping high-scoring chunks that are NOT the
annotated positive. These are what make a fine-tuned retriever discriminative in-domain:
random negatives are trivially separable and teach the model almost nothing, whereas a
chunk the base model already ranks #2 is exactly the confusion worth correcting.

The `margin` guard matters. PM209 manuals repeat near-identical boilerplate across pages
(safety notices, regulatory text), so the top hits for a query often include chunks that
are *legitimately* relevant but happen not to be the labelled positive. Training on those
as negatives teaches the model to reject correct answers. Anything scoring within
`margin` of the positive is therefore skipped as a probable false negative.
"""

from __future__ import annotations

import logging

from rag_qa.schemas import Chunk, TrainingExample

logger = logging.getLogger(__name__)


def mine_hard_negatives(
    examples: list[TrainingExample],
    retriever,
    num_negatives: int = 4,
    top_k: int = 50,
    margin: float = 0.02,
    skip_top: int = 1,
    batch_size: int = 256,
) -> list[TrainingExample]:
    """Attach up to `num_negatives` mined hard negatives to each example.

    `skip_top` discards the highest-ranked non-positive hits, which are the most likely
    to be unlabelled true positives.
    """
    mined = 0
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        results = retriever.retrieve_batch([e.query for e in batch], top_k=top_k)

        for example, candidates in zip(batch, results):
            positive_id = example.positive.chunk_id
            positive_score = next(
                (c.score for c in candidates if c.chunk.chunk_id == positive_id), None
            )

            negatives: list[Chunk] = []
            for rank, candidate in enumerate(candidates):
                if candidate.chunk.chunk_id == positive_id:
                    continue
                if rank < skip_top:
                    continue
                if positive_score is not None and candidate.score >= positive_score - margin:
                    continue    # too close to the positive to trust as a negative
                negatives.append(candidate.chunk)
                if len(negatives) >= num_negatives:
                    break

            example.negatives = negatives
            mined += len(negatives)

        if start and start % (batch_size * 8) == 0:
            logger.info("  mined negatives for %d/%d examples", start, len(examples))

    logger.info(
        "mined %d negatives for %d examples (%.1f per example)",
        mined, len(examples), mined / max(len(examples), 1),
    )
    return examples
