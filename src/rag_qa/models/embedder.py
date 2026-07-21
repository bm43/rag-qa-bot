from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "BAAI/bge-m3"

QUERY_INSTRUCTION: dict[str, str] = {
    "BAAI/bge-m3": "",
    "BAAI/bge-large-en-v1.5": "Represent this sentence for searching relevant passages: ",
}


def resolve_device(preferred: str | None = None) -> str:
    import torch

    if preferred:
        return preferred
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class Embedder:
    def __init__(self, model_name_or_path: str = DEFAULT_MODEL, device: str | None = None):
        self.model_name_or_path = model_name_or_path
        self.device = resolve_device(device)
        self.model = SentenceTransformer(model_name_or_path, device=self.device)
        self.query_instruction = QUERY_INSTRUCTION.get(model_name_or_path, "")

    def encode_queries(self, queries: list[str], batch_size: int = 32) -> np.ndarray:
        texts = [self.query_instruction + q for q in queries] if self.query_instruction else queries
        return self._encode(texts, batch_size)

    def encode_chunks(self, chunks, batch_size: int = 32) -> np.ndarray:
        texts = [c if isinstance(c, str) else c.text for c in chunks]
        return self._encode(texts, batch_size)

    def _encode(self, texts: list[str], batch_size: int) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 256,
        ).astype(np.float32)

    @property
    def dim(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    @property
    def max_seq_length(self) -> int:
        return self.model.max_seq_length

    def save(self, path: str) -> None:
        self.model.save(path)

    @classmethod
    def load(cls, path: str, device: str | None = None) -> "Embedder":
        return cls(model_name_or_path=path, device=device)
