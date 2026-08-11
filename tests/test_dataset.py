from rag_qa.data.dataset import NoDuplicatesBatchSampler
from rag_qa.schemas import Chunk, TrainingExample


def _examples(n_examples: int, n_distinct_positives: int) -> list[TrainingExample]:
    return [
        TrainingExample(
            query=f"q{i}",
            positive=Chunk(chunk_id=f"c{i % n_distinct_positives}", doc_id="d", text="t"),
            negatives=[],
        )
        for i in range(n_examples)
    ]


def test_no_duplicate_positive_within_a_batch():
    examples = _examples(200, n_distinct_positives=40)
    sampler = NoDuplicatesBatchSampler(examples, batch_size=16, seed=0)
    for batch in sampler:
        pids = [examples[i].positive.chunk_id for i in batch]
        assert len(pids) == len(set(pids)), "a batch contained a duplicate positive"


def test_batches_are_full_when_drop_last():
    examples = _examples(200, n_distinct_positives=40)
    sampler = NoDuplicatesBatchSampler(examples, batch_size=16, seed=0, drop_last=True)
    assert all(len(b) == 16 for b in sampler)


def test_len_matches_emitted_batch_count():
    examples = _examples(200, n_distinct_positives=40)
    sampler = NoDuplicatesBatchSampler(examples, batch_size=16, seed=0)
    assert len(list(sampler)) == len(sampler)


def test_terminates_when_positives_are_scarce():
    # 100 examples, only 5 distinct positives: at most 5 fit a batch, but it must not loop.
    examples = _examples(100, n_distinct_positives=5)
    sampler = NoDuplicatesBatchSampler(examples, batch_size=16, seed=0, drop_last=False)
    batches = list(sampler)
    for batch in batches:
        pids = [examples[i].positive.chunk_id for i in batch]
        assert len(pids) == len(set(pids))
        assert len(batch) <= 5
