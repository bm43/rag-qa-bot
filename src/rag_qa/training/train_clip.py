"""
Fine-tune a CLIP-family encoder to align PM209 page images with their text.

Production settings, given real hardware:

    batch_size      1024-32768
                    OpenAI CLIP -> 32,768
                    beyond 1-2k -> multi-GPU with a gathered loss (all_gather across ranks so the
                    
    epochs          ~30 over a corpus this small (10k pairs)
                    ~100k-500k samples-seen for larger corpora.
                    One epoch over 10k pairs is far too few updates for the projection heads to converge.

    lr              1e-5 to 5e-6

    schedule        cosine decay with ~2k-10k warmup steps

    optimizer       AdamW, weight_decay 0.1-0.2, betas (0.9, 0.98), eps 1e-6. high decay and beta2 adam specific.

    precision       bf16 mixed precision (amp_bf16). fp16 needs loss scaling and still
                    diverges on the logit_scale exponential.

    logit_scale     learned, clamped to <= 100 (ln(100) is around 4.6052). Unclamped it grows
                    without bound and the loss collapses.

    augmentation    RandomResizedCrop(scale=(0.9, 1.0)). Aggressive colour/flip
                    augmentation destroys document images. Text becomes unreadable and
                    a mirrored schematic is a different schematic.

    freezing        optionally freeze the text tower for the first epoch so the vision
                    tower adapts to document layout before the joint space shifts.

Data note -- two pairing strategies, selected by `train.clip_pair_source`:

    questions:   pairs each page image with a QUESTION that page answers,
                 drawn from data/annotations/*.jsonl. 9,880 pages carry at least one
                 question, 21,705 questions total.

    "page_text"  pairs each page image with the text printed on that page. This is weaker cuz the
                 text is exactly what the image depicts, so the model can succeed by learning
                 OCR-alignment rather than semantics, and it never sees the vocabulary
                 gap between how a user asks and how a manual writes.
"""

from __future__ import annotations

import json
import logging
import random
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from rag_qa.config import AppConfig
from rag_qa.data import store
from rag_qa.models.multimodal import CLIPEncoder

logger = logging.getLogger(__name__)

MAX_LOGIT_SCALE = 4.6052


class ImageTextPairs(Dataset):
    def __init__(self, pairs, preprocess, tokenizer, max_chars: int = 300):
        self.pairs = pairs
        self.preprocess = preprocess
        self.tokenizer = tokenizer
        self.max_chars = max_chars

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i):
        from PIL import Image

        image_path, text = self.pairs[i]
        with Image.open(image_path) as img:
            pixels = self.preprocess(img.convert("RGB"))
        tokens = self.tokenizer([text[: self.max_chars]])[0]
        return pixels, tokens


def build_pairs(chunks, annotations_dir: str, source: str) -> list[tuple[str, str]]:
    if source == "page_text":
        return [(c.image_path, c.text) for c in chunks]
    if source != "questions":
        raise ValueError(f"unknown clip_pair_source: {source!r}")

    questions: dict[str, list[str]] = defaultdict(list)
    for split in ("train", "val", "test"):
        path = Path(annotations_dir) / f"{split}.jsonl"
        if not path.exists():
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    questions[row["positive_chunk_id"]].append(row["query"])

    pairs = [
        (c.image_path, q) for c in chunks for q in questions.get(c.chunk_id, [])
    ]
    if not pairs:
        raise ValueError(
            "no (image, question) pairs found - run scripts/run_annotate.py first, "
            "or set clip_pair_source: page_text"
        )
    return pairs


def clip_contrastive_loss(image_emb, text_emb, logit_scale) -> torch.Tensor:
    logits_per_image = logit_scale * image_emb @ text_emb.T
    labels = torch.arange(len(image_emb), device=image_emb.device)
    return 0.5 * (
        torch.nn.functional.cross_entropy(logits_per_image, labels)
        + torch.nn.functional.cross_entropy(logits_per_image.T, labels)
    )


def run(cfg: AppConfig, max_examples: int | None = None) -> str:
    if cfg.train is None:
        raise ValueError("config has no `train` section")

    chunks = [c for c in store.read_chunks(cfg.paths.processed_dir) if c.image_path]
    pairs = build_pairs(chunks, cfg.paths.annotations_dir, cfg.train.clip_pair_source)

    limit = max_examples or cfg.train.max_train_samples
    if limit:
        random.Random(0).shuffle(pairs)
        pairs = pairs[:limit]
    logger.info(
        "training CLIP on %d (image, %s) pairs", len(pairs), cfg.train.clip_pair_source
    )

    encoder = CLIPEncoder(cfg.train.base_model, cfg.train.pretrained, device=cfg.train.device)
    model = encoder.model
    model.train()

    dataset = ImageTextPairs(pairs, encoder.preprocess, encoder.tokenizer)
    loader = DataLoader(
        dataset, batch_size=cfg.train.batch_size, shuffle=True, drop_last=True
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=0.1,
        betas=(0.9, 0.98),
        eps=1e-6,
    )
    total_steps = max(1, len(loader) * cfg.train.epochs)
    warmup = max(1, int(0.1 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return step / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return max(0.0, 0.5 * (1.0 + torch.cos(torch.tensor(3.14159 * progress)).item()))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    device = encoder.device

    for epoch in range(cfg.train.epochs):
        running = 0.0
        for i, (pixels, tokens) in enumerate(loader):
            pixels, tokens = pixels.to(device), tokens.to(device)

            image_emb = torch.nn.functional.normalize(model.encode_image(pixels), dim=-1)
            text_emb = torch.nn.functional.normalize(model.encode_text(tokens), dim=-1)
            loss = clip_contrastive_loss(image_emb, text_emb, model.logit_scale.exp())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            with torch.no_grad():
                model.logit_scale.clamp_(0, MAX_LOGIT_SCALE)

            running += loss.item()
            if (i + 1) % 5 == 0:
                logger.info(
                    "epoch %d  batch %d/%d  loss %.4f  lr %.2e",
                    epoch + 1, i + 1, len(loader), running / 5, scheduler.get_last_lr()[0],
                )
                running = 0.0

    model.eval()
    path = encoder.save(cfg.train.output_dir)
    logger.info("saved CLIP checkpoint to %s", path)
    return path
