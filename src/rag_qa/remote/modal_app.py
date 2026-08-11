from __future__ import annotations

import io
import zipfile
from pathlib import Path

import modal

TRAIN_DEPS = [
    "torch>=2.2",
    "transformers>=4.44",
    "sentence-transformers>=3.0",
    "open-clip-torch>=2.24",
    "pillow>=10.0",
    "faiss-cpu>=1.8",
    "accelerate>=0.33",
    "tiktoken>=0.7",
    "sentencepiece>=0.2",
    "protobuf>=4.0",
    "pydantic>=2.7",
    "pydantic-settings>=2.4",
    "pyyaml>=6.0",
    "numpy>=1.26",
]

_ROOT = Path(__file__).resolve().parents[3]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(*TRAIN_DEPS)
    .add_local_dir(str(_ROOT / "data" / "processed"), "/root/data/processed")
    .add_local_dir(str(_ROOT / "data" / "annotations"), "/root/data/annotations")
    .add_local_python_source("rag_qa")
)

# The reranker mines against this index only on a cache miss; ship it if present.
_index_dir = _ROOT / "data" / "index-small"
if _index_dir.is_dir():
    image = image.add_local_dir(str(_index_dir), "/root/data/index-small")

app = modal.App("rag-qa-train", image=image)


def _zip_dir(path: str) -> bytes:
    buf = io.BytesIO()
    root = Path(path)
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in root.rglob("*"):
            if file.is_file():
                zf.write(file, file.relative_to(root))
    return buf.getvalue()


@app.function(gpu="A10G", timeout=60 * 60 * 4)
def train_remote(
    task: str,
    config_dict: dict,
    limit: int | None = None,
    retriever_path: str | None = None,
    index_dir: str | None = None,
) -> tuple[str, bytes]:
    import os

    os.chdir("/root")

    from rag_qa.config import AppConfig
    from rag_qa.training import train_clip, train_embedder, train_reranker

    cfg = AppConfig(**config_dict)
    cfg.train.device = "cuda"

    if task == "embedder":
        out = train_embedder.run(cfg, max_examples=limit)
    elif task == "clip":
        out = train_clip.run(cfg, max_examples=limit)
    elif task == "reranker":
        out = train_reranker.run(cfg, retriever_path, index_dir, max_examples=limit)
    else:
        raise ValueError(f"unsupported task: {task}")

    return out, _zip_dir(out)


def run_remote(
    cfg,
    task: str,
    gpu: str,
    limit: int | None,
    retriever_path: str | None,
    index_dir: str | None,
) -> str:
    output_dir = cfg.train.output_dir
    fn = train_remote.with_options(gpu=gpu) if gpu else train_remote
    with modal.enable_output(), app.run():
        _, payload = fn.remote(
            task=task,
            config_dict=cfg.model_dump(),
            limit=limit,
            retriever_path=retriever_path,
            index_dir=index_dir,
        )

    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        zf.extractall(dest)
    return str(dest)
