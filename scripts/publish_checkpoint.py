from __future__ import annotations

import argparse
from pathlib import Path

CARD = """---
license: mit
library_name: sentence-transformers
tags:
  - sentence-transformers
  - retrieval
  - information-retrieval
  - product-manuals
datasets:
  - PM209
---

# {repo}

{description}

Fine-tuned from `{base}` on PM209 (MPMQA, AAAI 2023) — 209 consumer-electronics product
manuals, 10,025 page-level chunks.

## Results

| Configuration | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@10 |
|---|---|---|---|---|---|
| zero-shot | 0.2744 | 0.4767 | 0.5574 | 0.3703 | 0.4088 |
| fine-tuned | 0.3230 | 0.5305 | 0.6039 | 0.4188 | 0.4569 |

3,870 held-out test queries against all 10,025 chunks.

## Usage

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("{repo}")
embeddings = model.encode(["how do I clean the debris filter?"])
```

Training code: https://github.com/bm43/rag-qa-bot
"""


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Upload a local checkpoint to the Hugging Face Hub."
    )
    ap.add_argument("checkpoint", help="local checkpoint directory")
    ap.add_argument("repo", help="target repo id, e.g. bm43/bge-small-pm209")
    ap.add_argument("--base", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--description", default="Fine-tuned dense retriever for product manuals.")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="write the card, upload nothing")
    args = ap.parse_args()

    path = Path(args.checkpoint)
    if not path.is_dir():
        raise SystemExit(f"no such checkpoint directory: {path}")

    card = CARD.format(repo=args.repo, base=args.base, description=args.description)
    (path / "README.md").write_text(card, encoding="utf-8")
    print(f"wrote model card to {path / 'README.md'}")

    if args.dry_run:
        print("dry run - nothing uploaded")
        return

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.repo, private=args.private, exist_ok=True)
    api.upload_folder(folder_path=str(path), repo_id=args.repo)
    print(f"uploaded {path} -> https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
