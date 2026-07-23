from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from rag_qa.config import load_config
from rag_qa.inference.pipeline import RAGPipeline

logger = logging.getLogger(__name__)
_pipeline: RAGPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pipeline
    config_path = os.environ.get("RAG_CONFIG", "configs/inference.yaml")
    try:
        _pipeline = RAGPipeline.from_config(load_config(config_path))
        logger.info("pipeline ready from %s", config_path)
    except Exception as exc:
        logger.error("pipeline failed to load: %s", exc)
        _pipeline = None
    yield
    _pipeline = None


app = FastAPI(title="Domain-Specific QA Bot", lifespan=lifespan)


class QueryRequest(BaseModel):
    query: str
    top_k: int | None = None


def _require_pipeline() -> RAGPipeline:
    if _pipeline is None:
        raise HTTPException(503, "pipeline not initialized - check the index and config")
    return _pipeline


def _serialize(item) -> dict:
    return {
        "chunk_id": item.chunk.chunk_id,
        "score": round(item.score, 4),
        "stage": item.stage,
        "manual_id": item.chunk.metadata.get("manual_id"),
        "page_no": item.chunk.metadata.get("page_no"),
        "text": item.chunk.text,
    }


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "pipeline_ready": _pipeline is not None,
        "reranker": _pipeline.reranker is not None if _pipeline else False,
        "multimodal": _pipeline.multimodal_available if _pipeline else False,
        "generation_available": bool(os.environ.get("ANTHROPIC_API_KEY")),
    }


@app.post("/search")
def search(req: QueryRequest) -> dict:
    pipeline = _require_pipeline()
    results = pipeline.retrieve(req.query)
    if req.top_k:
        results = results[: req.top_k]
    return {"query": req.query, "results": [_serialize(r) for r in results]}


@app.post("/images")
def images(req: QueryRequest) -> dict:
    pipeline = _require_pipeline()
    if not pipeline.multimodal_available:
        raise HTTPException(503, "multimodal retrieval unavailable - build the image index")
    results = pipeline.retrieve_images(req.query, top_k=req.top_k or 5)
    return {
        "query": req.query,
        "results": [
            {
                "chunk_id": r.chunk.chunk_id,
                "score": round(r.score, 4),
                "stage": r.stage,
                "image_path": r.chunk.image_path,
                "manual_id": r.chunk.metadata.get("manual_id"),
                "page_no": r.chunk.metadata.get("page_no"),
            }
            for r in results
        ],
    }


@app.post("/ask")
def ask(req: QueryRequest) -> dict:
    pipeline = _require_pipeline()
    try:
        answer = pipeline.answer(req.query)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    return {
        "query": answer.query,
        "answer": answer.text,
        "citations": [_serialize(c) for c in answer.citations],
    }
