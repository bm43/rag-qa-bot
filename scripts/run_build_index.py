from __future__ import annotations

import argparse

from rag_qa.config import load_config
from rag_qa.index import build_index


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/index.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    path = build_index.run(cfg)
    print(f"index built at: {path}")


if __name__ == "__main__":
    main()
