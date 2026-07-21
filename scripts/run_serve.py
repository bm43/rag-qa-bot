# RAG_CONFIG=configs/inference.yaml python scripts/run_serve.py

from __future__ import annotations

import argparse
import os

import uvicorn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/inference.yaml")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    os.environ.setdefault("RAG_CONFIG", args.config)
    uvicorn.run("rag_qa.serving.api:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
