# GenAI disclosure: Claude (Anthropic) generated this file.
"""Rescore saved evaluation samples with the current ``is_correct``. No GPU needed.

Prints each benchmark's saved and rescored accuracy. Changes no files.

    python scripts/rescore_samples.py --config configs/sdpo.yaml --runs runs
"""

from __future__ import annotations

import argparse
from pathlib import Path

from gram_sdpo.config import load_config
from gram_sdpo.data.data import Problem
from gram_sdpo.evaluation.evaluate import benchmark_problems
from gram_sdpo.scoring.scoring import is_correct
from gram_sdpo.utils.samples import read_samples


def rescore(path: Path, problems: list[Problem]) -> tuple[float, float]:
    """Return ``(saved accuracy, rescored accuracy)`` for one sample file."""
    records = read_samples(path)
    saved = sum(r["correct"] for r in records)
    new = sum(is_correct(r["text"], problems[r["problem"]].answer, r["finished"]) for r in records)
    return saved / len(records), new / len(records)


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Rescore saved evaluation samples.")
    parser.add_argument("--config", default="configs/sdpo.yaml")
    parser.add_argument("--runs", type=Path, required=True, help="Folder holding the run folders.")
    args = parser.parse_args(argv)
    benchmarks, _ = benchmark_problems(load_config(args.config))
    print(f"{'run':44s} {'checkpoint':11s} {'benchmark':9s} {'saved':>6s} {'new':>6s}")
    for path in sorted(args.runs.glob("*/eval/*/*.jsonl.gz")):
        name = path.name.removesuffix(".jsonl.gz")
        if name in benchmarks:
            saved, new = rescore(path, benchmarks[name])
            run, checkpoint = path.parents[2].name, path.parent.name
            print(f"{run:44s} {checkpoint:11s} {name:9s} {saved:6.3f} {new:6.3f}")


if __name__ == "__main__":
    main()
