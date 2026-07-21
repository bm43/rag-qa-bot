"""Pipeline smoke test with fakes — verifies wiring (route->retrieve->rerank->generate)
without loading real models. Flesh out once the stubs return real objects.
"""

import pytest


@pytest.mark.skip(reason="implement RAGPipeline + fakes first")
def test_pipeline_answer_flow():
    # TODO: inject fake retriever/reranker/generator; assert answer() calls each in order
    #       and returns an Answer whose citations come from the reranked candidates.
    ...
