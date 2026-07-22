"""Configs must stay in sync with the schema and with each other.

These caught a real bug: configs/inference.yaml pointed at checkpoints that were never
trained (bge-m3-domain, deberta-v3-reranker, clip-schematics), so `run_serve.py` failed
on a fresh clone even though every unit test passed.
"""

from pathlib import Path

import pytest
import yaml

from rag_qa.config import load_config

CONFIG_DIR = Path("configs")
CONFIGS = sorted(CONFIG_DIR.glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_config_validates_against_schema(path):
    load_config(path)


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_no_unknown_keys_silently_dropped(path):
    """A typo'd key must not be silently ignored by pydantic."""
    raw = yaml.safe_load(path.read_text()) or {}
    cfg = load_config(path)
    for section in ("train", "index", "inference"):
        if section not in raw:
            continue
        model = getattr(cfg, section)
        unknown = set(raw[section]) - set(type(model).model_fields)
        assert not unknown, f"{path.name}: unknown keys in `{section}`: {unknown}"


def test_inference_config_references_no_deleted_modules():
    """clip_path was removed with the CLIP module; it must not reappear."""
    raw = yaml.safe_load((CONFIG_DIR / "inference.yaml").read_text())
    assert "clip_path" not in raw["inference"]


def test_train_and_index_agree_on_the_mining_index():
    """Hard-negative mining reads cfg.paths.index_dir, which must have been built by
    the same base_model — otherwise the vectors are meaningless and dims mismatch."""
    train = load_config(CONFIG_DIR / "train_embedder.yaml")
    index = load_config(CONFIG_DIR / "index.yaml")
    assert train.paths.index_dir == index.paths.index_dir, (
        "train_embedder.yaml mines against a different index than index.yaml builds"
    )
    assert train.train.base_model == index.index.embedder_path, (
        "the mining index must be built with the same model being fine-tuned"
    )


def test_hybrid_alpha_matches_bm25_availability():
    """hybrid_alpha < 1.0 blends in BM25 scores, which only exist if build_bm25 is on."""
    index = load_config(CONFIG_DIR / "index.yaml")
    inference = load_config(CONFIG_DIR / "inference.yaml")
    if not index.index.build_bm25:
        assert inference.inference.hybrid_alpha == 1.0, (
            "hybrid_alpha < 1.0 requires build_bm25: true"
        )
