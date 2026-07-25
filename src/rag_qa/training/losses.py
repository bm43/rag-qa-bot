from __future__ import annotations

import torch
import torch.nn.functional as F


def info_nce(
    query_emb: torch.Tensor,
    positive_emb: torch.Tensor,
    negative_emb: torch.Tensor | None = None,
    temperature: float = 0.05,
) -> torch.Tensor:
    batch_size = query_emb.size(0)

    logits = query_emb @ positive_emb.T # important

    if negative_emb is not None and negative_emb.numel() > 0:
        hard = torch.einsum("bd,bnd->bn", query_emb, negative_emb)
        logits = torch.cat([logits, hard], dim=1)

    logits = logits / temperature
    targets = torch.arange(batch_size, device=query_emb.device)
    return F.cross_entropy(logits, targets)


def triplet_loss(
    anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor, margin: float = 0.2
) -> torch.Tensor:
    pos_dist = 1.0 - F.cosine_similarity(anchor, positive)
    neg_dist = 1.0 - F.cosine_similarity(anchor, negative)
    return F.relu(pos_dist - neg_dist + margin).mean()


def rerank_ce_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits.squeeze(-1), labels.float())


LOSS_REGISTRY = {
    "infonce": info_nce,
    "mnrl": info_nce,
    "triplet": triplet_loss,
    "ce": rerank_ce_loss,
}
