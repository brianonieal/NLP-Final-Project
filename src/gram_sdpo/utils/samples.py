# GenAI disclosure: Claude (Anthropic) generated this file. Not yet reviewed by a person.
"""Saved evaluation samples: the file format and the metrics computed from it.

``evaluation/evaluate.py`` writes one ``<run>/eval/<checkpoint>/<benchmark>.jsonl.gz``
per benchmark and ``analysis/budget_curve.py`` reads it back. Both live above
this module, so the format and the metric arithmetic are defined once, here.

Each line is one sample::

    {"problem": 0, "sample": 3, "tokens": 812, "finished": true, "correct": false,
     "epistemic": 4, "max_new_tokens": 32768, "text": "..."}

A file is written under a temporary name and renamed when it is complete, so
a file at the final path is never a partial one.
"""

from __future__ import annotations

import gzip
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

SAMPLE_SUFFIX = ".jsonl.gz"
# The response budget of result files written before the budget was recorded.
LEGACY_MAX_NEW_TOKENS = 4096


def samples_file(samples_dir: str | Path, benchmark: str) -> Path:
    """Return the path of one benchmark's sample file.

    Args:
        samples_dir: The checkpoint's sample folder, ``<run>/eval/<checkpoint>``.
        benchmark: The benchmark name.

    Returns:
        ``<samples_dir>/<benchmark>.jsonl.gz``.
    """
    return Path(samples_dir) / f"{benchmark}{SAMPLE_SUFFIX}"


def write_samples(path: str | Path, records: list[dict[str, Any]]) -> Path:
    """Write sample records to ``path`` through a temporary file.

    Args:
        path: The final file path.
        records: One dictionary per sample.

    Returns:
        The final path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with gzip.open(temporary, "wt", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def read_samples(path: str | Path) -> list[dict[str, Any]]:
    """Read every sample record from a file written by ``write_samples``.

    Args:
        path: The sample file.

    Returns:
        The records in file order.
    """
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _mean(values: list[float]) -> float:
    """Average a list, returning 0.0 for an empty one."""
    return sum(values) / len(values) if values else 0.0


def sample_metrics(records: list[dict[str, Any]]) -> dict[str, float]:
    """Compute one benchmark's metrics from its sample records.

    Args:
        records: Records with ``problem``, ``tokens``, ``finished``,
            ``correct``, and ``epistemic``.

    Returns:
        ``k``, ``problems``, ``acc_at_k`` (accuracy averaged over each
        problem's samples, then over problems), ``pass_at_k`` (share of
        problems with at least one correct sample), ``mean_response_tokens``,
        ``mean_epistemic_tokens``, and ``unfinished_fraction``.
    """
    by_problem: dict[int, list[bool]] = defaultdict(list)
    for record in records:
        by_problem[int(record["problem"])].append(bool(record["correct"]))
    problems = len(by_problem)
    return {
        "k": float(len(records) / problems) if problems else 0.0,
        "problems": float(problems),
        "acc_at_k": _mean([_mean([float(c) for c in group]) for group in by_problem.values()]),
        "pass_at_k": _mean([float(any(group)) for group in by_problem.values()]),
        "mean_response_tokens": _mean([float(r["tokens"]) for r in records]),
        "mean_epistemic_tokens": _mean([float(r["epistemic"]) for r in records]),
        "unfinished_fraction": _mean([float(not r["finished"]) for r in records]),
    }


def is_complete(records: list[dict[str, Any]], problems: int, k: int, max_new_tokens: int) -> bool:
    """Check that saved records match the evaluation about to run.

    Args:
        records: Records read from a sample file.
        problems: The number of problems in the benchmark now.
        k: Samples per problem now.
        max_new_tokens: The response budget now.

    Returns:
        ``True`` when the records hold exactly ``k`` samples for each of
        ``problems`` problems, all sampled with ``max_new_tokens``.
    """
    expected = {(p, s) for p in range(problems) for s in range(k)}
    found = {(int(r["problem"]), int(r["sample"])) for r in records}
    budgets = {r.get("max_new_tokens") for r in records}
    return len(records) == len(expected) and found == expected and budgets == {max_new_tokens}
