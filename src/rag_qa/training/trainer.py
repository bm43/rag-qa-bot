from __future__ import annotations

import logging
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from rag_qa.training.losses import info_nce

logger = logging.getLogger(__name__)


class BiEncoderTrainer:
    def __init__(
        self,
        model,
        lr: float = 2e-5,
        temperature: float = 0.05,
        warmup_ratio: float = 0.1,
        accum_steps: int = 1,
        max_grad_norm: float = 1.0,
    ):
        self.model = model
        self.device = model.device
        self.temperature = temperature
        self.accum_steps = accum_steps
        self.max_grad_norm = max_grad_norm
        self.lr = lr
        self.warmup_ratio = warmup_ratio

    def _encode(self, texts: list[str]) -> torch.Tensor:
        preprocess = getattr(self.model, "preprocess", None) or self.model.tokenize
        features = preprocess(texts)
        features = {
            k: (v.to(self.device) if isinstance(v, torch.Tensor) else v)
            for k, v in features.items()
        }
        out = self.model(features)["sentence_embedding"]
        return torch.nn.functional.normalize(out, p=2, dim=1)

    def fit(self, loader: DataLoader, epochs: int = 1, log_every: int = 20) -> None:
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr)
        total_steps = max(1, (len(loader) * epochs) // self.accum_steps)
        warmup_steps = int(total_steps * self.warmup_ratio)

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return step / max(1, warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return max(0.0, 1.0 - progress)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        self.model.train()

        step = 0
        for epoch in range(epochs):
            running, t0 = 0.0, time.time()
            for i, batch in enumerate(loader):
                query_emb = self._encode(batch["queries"])
                positive_emb = self._encode(batch["positives"])

                negative_emb = None
                negatives = batch["negatives"]
                if negatives and negatives[0]:
                    num_neg = len(negatives[0])
                    flat = [text for row in negatives for text in row]
                    negative_emb = self._encode(flat).view(len(negatives), num_neg, -1)

                loss = info_nce(query_emb, positive_emb, negative_emb, self.temperature)
                (loss / self.accum_steps).backward()
                running += loss.item()

                if (i + 1) % self.accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    step += 1

                if (i + 1) % log_every == 0:
                    rate = (i + 1) / (time.time() - t0)
                    logger.info(
                        "epoch %d  batch %d/%d  loss %.4f  lr %.2e  %.1f batch/s",
                        epoch + 1, i + 1, len(loader), running / log_every,
                        scheduler.get_last_lr()[0], rate,
                    )
                    running = 0.0

        self.model.eval()

    def save(self, path: str | Path) -> str:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.model.save(str(path))
        logger.info("saved checkpoint to %s", path)
        return str(path)
