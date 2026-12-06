# GenAI disclosure: Claude (Anthropic) generated this file. Not yet reviewed by a person.
"""Accuracy as it would have been at shorter response budgets.

Run it with ``python -m gram_sdpo.analysis.budget_curve --run runs/sdpo_think_jsd
--checkpoint base``. It reads the saved samples in ``<run>/eval/<checkpoint>/``,
prints one table, and writes it to ``<run>/eval/<checkpoint>/budget_curve.csv``.

The rule at a cap C: a sample is unchanged when it finished and used at most
C tokens. Any other sample is counted as unfinished and wrong at C. Caps above
the budget the samples were drawn with are left out, because a sample cut off
there might have finished with more room, and the files cannot say.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from gram_sdpo.utils.logging_utils import configure_logging, get_logger
from gram_sdpo.utils.samples import SAMPLE_SUFFIX, read_samples, sample_metrics

logger = get_logger(__name__)

DEFAULT_CAPS = [4096, 8192, 16384, 24576, 32768]
CSV_NAME = "budget_curve.csv"
COLUMNS = ["benchmark", "cap", "acc_at_k", "unfinished_fraction", "problems", "k"]


def cap_records(records: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
    """Return the records as they would have been with a ``cap``-token budget.

    Args:
        records: Sample records from ``read_samples``.
        cap: The shorter budget.

    Returns:
        New records. A record that did not finish within ``cap`` tokens is
        marked unfinished and wrong.
    """
    capped = []
    for record in records:
        kept = bool(record["finished"]) and int(record["tokens"]) <= cap
        capped.append({**record, "finished": kept, "correct": kept and bool(record["correct"])})
    return capped


def budget_rows(samples_dir: str | Path, caps: list[int] | None = None) -> list[dict[str, Any]]:
    """Compute Acc@k and the unfinished share at each cap for every benchmark.

    Args:
        samples_dir: ``<run>/eval/<checkpoint>``, holding ``<benchmark>.jsonl.gz``.
        caps: Budgets to try. Caps above a benchmark's own budget are skipped.
            The full budget is always included.

    Returns:
        One row per benchmark and cap, sorted by benchmark and then cap.
    """
    caps = DEFAULT_CAPS if caps is None else caps
    rows = []
    for path in sorted(Path(samples_dir).glob(f"*{SAMPLE_SUFFIX}")):
        benchmark = path.name[: -len(SAMPLE_SUFFIX)]
        records = read_samples(path)
        budget = max(int(r.get("max_new_tokens", 0)) for r in records) if records else 0
        skipped = [cap for cap in caps if cap > budget]
        if skipped:
            logger.info("%s: budget %d, so caps %s are left out", benchmark, budget, skipped)
        for cap in sorted({cap for cap in caps if cap <= budget} | {budget}):
            metrics = sample_metrics(cap_records(records, cap))
            rows.append(
                {
                    "benchmark": benchmark,
                    "cap": cap,
                    "acc_at_k": metrics["acc_at_k"],
                    "unfinished_fraction": metrics["unfinished_fraction"],
                    "problems": int(metrics["problems"]),
                    "k": metrics["k"],
                }
            )
    return rows


def format_table(rows: list[dict[str, Any]]) -> str:
    """Render the rows as a plain-text table.

    Args:
        rows: Rows from ``budget_rows``.

    Returns:
        The table, or a one-line note when there are no rows.
    """
    if not rows:
        return "No sample files found.\n"
    lines = [f"{'benchmark':<12} {'cap':>7} {'acc_at_k':>9} {'unfinished':>11}"]
    for row in rows:
        lines.append(
            f"{row['benchmark']:<12} {row['cap']:>7} {row['acc_at_k']:>9.4f} "
            f"{row['unfinished_fraction']:>11.4f}"
        )
    return "\n".join(lines) + "\n"


def write_csv(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Write the rows to a CSV file.

    Args:
        rows: Rows from ``budget_rows``.
        path: The CSV path.

    Returns:
        The path written.
    """
    path = Path(path)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point for the truncation curve."""
    parser = argparse.ArgumentParser(description="Accuracy at shorter response budgets.")
    parser.add_argument("--run", required=True, help="The run folder, e.g. runs/sdpo_think_jsd.")
    parser.add_argument("--checkpoint", default="base", help="Checkpoint name, e.g. base.")
    parser.add_argument("--caps", nargs="+", type=int, default=DEFAULT_CAPS, help="Budgets to try.")
    args = parser.parse_args(argv)
    configure_logging()
    samples_dir = Path(args.run) / "eval" / args.checkpoint
    if not samples_dir.is_dir():
        raise SystemExit(f"No saved samples at {samples_dir}. Evaluate the checkpoint first.")
    rows = budget_rows(samples_dir, args.caps)
    print(format_table(rows), end="")
    if rows:
        logger.info("Wrote %s", write_csv(rows, samples_dir / CSV_NAME))


if __name__ == "__main__":
    main()
