
from __future__ import annotations

import json
from pathlib import Path

RESULTS_PATH = Path("results/results.jsonl")
COLUMNS = ["recall@1", "recall@5", "recall@10", "mrr", "ndcg@10"]


def main() -> None:
    if not RESULTS_PATH.exists():
        raise SystemExit(f"no results at {RESULTS_PATH} - run scripts/run_eval.py first")

    # Later runs with the same tag supersede earlier ones.
    runs: dict[str, dict] = {}
    with open(RESULTS_PATH, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                runs[row["tag"]] = row

    header = "| Configuration | " + " | ".join(c.replace("@", "@") for c in COLUMNS) + " |"
    sep = "|" + "---|" * (len(COLUMNS) + 1)
    print(header)
    print(sep)
    for tag, row in runs.items():
        cells = " | ".join(f"{row.get(c, float('nan')):.4f}" for c in COLUMNS)
        print(f"| {tag} | {cells} |")

    any_run = next(iter(runs.values()))
    print(
        f"\nEvaluated on {any_run['split']} split: "
        f"{int(any_run['num_queries'])} queries against {any_run['corpus_size']} chunks."
    )


if __name__ == "__main__":
    main()
