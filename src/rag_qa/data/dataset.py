"""Torch datasets and collators that feed the training loops."""

from __future__ import annotations

import random

from torch.utils.data import Dataset, Sampler

from rag_qa.schemas import TrainingExample


class PairDataset(Dataset):
    """(query, positive, [negatives]) for the bi-encoder.

    Negatives are optional: with none, InfoNCE falls back to in-batch negatives only.
    Each example exposes a FIXED number of negatives so the collated tensor is
    rectangular; examples with too few are padded by resampling their own negatives.
    """

    def __init__(self, examples: list[TrainingExample], num_negatives: int = 0, seed: int = 0):
        self.examples = examples
        self.num_negatives = num_negatives
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, i: int) -> dict:
        ex = self.examples[i]
        negatives = [n.text for n in ex.negatives][: self.num_negatives]
        while self.num_negatives and len(negatives) < self.num_negatives:
            negatives.append(self.rng.choice(negatives) if negatives else ex.positive.text)
        return {"query": ex.query, "positive": ex.positive.text, "negatives": negatives}


def pair_collate(batch: list[dict]) -> dict:
    """Flatten a batch into parallel text lists for the encoder."""
    return {
        "queries": [b["query"] for b in batch],
        "positives": [b["positive"] for b in batch],
        "negatives": [b["negatives"] for b in batch],
    }


class NoDuplicatesBatchSampler(Sampler[list[int]]):
    """Yield batches whose positives are all distinct.

    InfoNCE treats every other positive in the batch as a negative, so if the same
    positive chunk appears twice in a batch, one query's correct answer becomes another
    query's in-batch negative -- a false negative. PM209 pages answer several questions
    each, so this happens under plain shuffling. Mirrors sentence-transformers'
    BatchSamplers.NO_DUPLICATES.
    """

    def __init__(
        self, examples: list[TrainingExample], batch_size: int, seed: int = 0, drop_last: bool = True
    ):
        self.positive_ids = [ex.positive.chunk_id for ex in examples]
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.rng = random.Random(seed)

    def __iter__(self):
        remaining = list(range(len(self.positive_ids)))
        self.rng.shuffle(remaining)

        while remaining:
            batch: list[int] = []
            seen: set[str] = set()
            deferred: list[int] = []
            for idx in remaining:
                pid = self.positive_ids[idx]
                if pid in seen:
                    deferred.append(idx)
                else:
                    batch.append(idx)
                    seen.add(pid)
                    if len(batch) == self.batch_size:
                        break
            emitted = set(batch)
            remaining = [i for i in remaining if i not in emitted]
            if len(batch) == self.batch_size or (batch and not self.drop_last):
                yield batch
            elif not batch:
                # Everything left collides on already-seen positives; stop rather than loop.
                break

    def __len__(self) -> int:
        n = len(self.positive_ids)
        return n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size


class RerankDataset(Dataset):
    """Labelled (query, chunk) pairs for the cross-encoder: positive=1, negatives=0.

    Every positive is paired with `num_negatives` mined negatives, so the class balance
    is fixed by construction rather than left to chance.
    """

    def __init__(self, examples: list[TrainingExample], num_negatives: int = 4):
        self.rows: list[tuple[str, str, int]] = []
        for ex in examples:
            self.rows.append((ex.query, ex.positive.text, 1))
            for neg in ex.negatives[:num_negatives]:
                self.rows.append((ex.query, neg.text, 0))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[str, str, int]:
        return self.rows[i]


def rerank_collate(batch: list[tuple[str, str, int]]) -> dict:
    return {
        "queries": [b[0] for b in batch],
        "documents": [b[1] for b in batch],
        "labels": [b[2] for b in batch],
    }
