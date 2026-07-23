"""Config loading. YAML files under configs/ deserialize into these typed models.

Each stage (data / training / index / inference) has its own config section, but they
share one loader so paths and model names stay consistent across the pipeline.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel


class PathsConfig(BaseModel):
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    annotations_dir: str = "data/annotations"
    index_dir: str = "data/index"
    checkpoints_dir: str = "checkpoints"


class DataConfig(BaseModel):
    chunk_size: int = 512
    chunk_overlap: int = 64
    ocr_enabled: bool = True          # run OCR on schematic images during ingest

    # --- PM209 ---
    dataset: str = "pm209"            # "pm209" | "directory" (generic filesystem walk)
    pm209_root: str = "data/raw/PM209"
    splits: tuple[str, ...] = ("train", "val", "test")
    # Freeze the corpus slice here. Empty = all 209 manuals. The slice MUST be fixed
    # before annotation, or labels reference chunks that aren't in the index.
    manuals: list[str] = []
    # Safety valve, not a target: pages are the retrieval unit and max out around 742
    # words, so this effectively yields one chunk per page.
    max_chunk_words: int = 800


class TrainConfig(BaseModel):
    task: str                          # "embedder" | "reranker" | "clip"
    base_model: str                    # HF id, e.g. "BAAI/bge-m3"
    output_dir: str
    pretrained: str = "laion2b_s34b_b79k"   # clip only: open_clip pretrained tag
    max_train_samples: int | None = None    # cap the training set (demo runs)
    clip_pair_source: str = "questions"     # clip only: "questions" | "page_text"
    # "cpu" is the reliable default on Apple Silicon: MPS uses unified memory that
    # fragments over a long run and OOMs (measured — a full epoch never completed on MPS),
    # while CPU trains this 33M model at ~1s/batch off system RAM. Set "mps" to opt in.
    device: str = "cpu"
    epochs: int = 3
    batch_size: int = 32
    lr: float = 2e-5
    max_seq_len: int = 512
    num_hard_negatives: int = 4
    loss: str = "mnrl"                 # "mnrl" | "infonce" | "triplet" | "ce"
    eval_at_k: tuple[int, ...] = (1, 5, 10)


class IndexConfig(BaseModel):
    embedder_path: str                 # bi-encoder used to embed the corpus
    backend: str = "numpy"             # "numpy" | "faiss"
    normalize: bool = True
    build_bm25: bool = False           # sparse index for hybrid retrieval


class InferenceConfig(BaseModel):
    embedder_path: str
    reranker_path: str | None = None   # None = serve dense results unreranked
    clip_path: str | None = None       # None = text-only retrieval
    image_index_dir: str | None = None # CLIP image index, built by build_image_index
    top_k_dense: int = 50              # candidates from dense/hybrid retrieval
    top_k_rerank: int = 8              # kept after cross-encoder rerank
    hybrid_alpha: float = 1.0          # 1.0 = dense only, 0.0 = BM25 only
    generator_model: str = "claude-sonnet-5"
    max_context_chunks: int = 8


class AppConfig(BaseModel):
    paths: PathsConfig = PathsConfig()
    data: DataConfig = DataConfig()
    train: TrainConfig | None = None
    index: IndexConfig | None = None
    inference: InferenceConfig | None = None


def load_config(path: str | Path) -> AppConfig:
    """Load a YAML config file into a validated `AppConfig`."""
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return AppConfig(**raw)
