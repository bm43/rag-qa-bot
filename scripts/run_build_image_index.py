from __future__ import annotations

import argparse
import logging

from rag_qa.config import load_config
from rag_qa.index import image_index


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/inference.yaml")
    ap.add_argument("--clip", default="checkpoints/clip-pm209")
    ap.add_argument("--out", default="data/image-index")
    ap.add_argument("--max-images", type=int, default=400)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_config(args.config)
    path = image_index.build(
        cfg.paths.processed_dir, args.out, args.clip, max_images=args.max_images
    )
    print(f"\nimage index: {path}")


if __name__ == "__main__":
    main()
