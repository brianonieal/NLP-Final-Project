# GenAI disclosure: Claude (Anthropic) generated this file. Brian Onieal reviewed it.
"""Collect evaluation files from every run into one table.

Run it with ``python -m gram_sdpo.analysis.report --runs runs``. It writes
``results.csv`` and ``results.md`` (one row per ``<run>/eval/*.json``) and
``drift_by_layer.csv`` (the per-layer drift scan from both ``<run>/eval`` and
``<run>/drift``, one row per layer) into the runs folder.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import yaml

from gram_sdpo.utils.logging_utils import configure_logging, get_logger
from gram_sdpo.utils.samples import LEGACY_MAX_NEW_TOKENS

logger = get_logger(__name__)

BASE_COLUMNS = [
    "run",
    "checkpoint",
    "step",
    "seed",
    "gram_weight",
    "kl_weight",
    "max_new_tokens",
    "gram_distance",
]
DRIFT_COLUMNS = [
    "run",
    "checkpoint",
    "step",
    "source",
    "layer",
    "gram",
    "gram_std",
    "cka",
    "cka_std",
]
DRIFT_FILE = "drift_by_layer.csv"
BENCHMARK_METRICS = [
    "acc_at_k",
    "unfinished_fraction",
    "mean_response_tokens",
    "mean_epistemic_tokens",
]


def anchor_layers(run_dir: Path) -> list[int]:
    """Return ``loss.gram_layers`` from the run folder's ``config.yaml``.

    Args:
        run_dir: A run folder, written by ``training/train.py``.

    Returns:
        The anchored hidden-state indices as configured (possibly negative).
        ``[-1]``, the default, when the folder has no ``config.yaml``.
    """
    path = run_dir / "config.yaml"
    if not path.exists():
        return [-1]
    saved = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return list((saved.get("loss") or {}).get("gram_layers", [-1]))


def cka_columns(drift: dict[str, Any], layers: list[int]) -> dict[str, Any]:
    """CKA with the base model at the last state and at each anchored state.

    Args:
        drift: A result file's ``"drift"`` entry, or ``{}`` when it has none.
        layers: The run's ``loss.gram_layers``.

    Returns:
        ``{"cka_final": ...}`` plus ``cka_layer_<i>`` for every anchored state
        ``i`` (as a non-negative index) other than the last. Without a drift
        entry the state count is unknown, so only ``cka_final`` is set, to
        ``None``; the report leaves the other cells of that row empty.
    """
    if not drift:
        return {"cka_final": None}
    last = len(drift) - 1
    columns = {"cka_final": drift[str(last)]["cka"]}
    for layer in layers:
        state = layer % len(drift)
        if state != last:
            columns[f"cka_layer_{state}"] = drift[str(state)]["cka"]
    return columns


def collect_rows(runs_root: str | Path) -> list[dict[str, Any]]:
    """Read every ``<run>/eval/*.json`` file under ``runs_root``.

    Args:
        runs_root: Folder that holds the run folders.

    Returns:
        One flat row per evaluated checkpoint, sorted by run and step.
        Benchmark metrics become columns such as ``aime24_acc_at_k``.
        Files written before ``max_new_tokens`` was recorded were sampled
        with 4096 tokens, so that is what their row shows. ``cka_final`` and
        ``cka_layer_<i>`` (the run's anchored states, from its
        ``config.yaml``) come from the file's ``"drift"`` entry and are empty
        for files written before it existed.
    """
    rows = []
    for path in sorted(Path(runs_root).glob("*/eval/*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        row = {column: result.get(column) for column in BASE_COLUMNS}
        row["max_new_tokens"] = result.get("max_new_tokens", LEGACY_MAX_NEW_TOKENS)
        row.update(cka_columns(result.get("drift") or {}, anchor_layers(path.parent.parent)))
        for benchmark, metrics in result.get("benchmarks", {}).items():
            for metric in BENCHMARK_METRICS:
                row[f"{benchmark}_{metric}"] = metrics.get(metric)
        rows.append(row)
    rows.sort(key=lambda r: (str(r["run"]), int(r["step"] or 0)))
    # Every row gets every CKA column, right after the base columns, so a
    # column first seen in a later row does not land after the benchmarks.
    layer_columns = sorted(
        {key for row in rows for key in row if key.startswith("cka_layer_")},
        key=lambda key: int(key.removeprefix("cka_layer_")),
    )
    leading = [*BASE_COLUMNS, "cka_final", *layer_columns]
    return [
        {
            **{key: row.get(key) for key in leading},
            **{k: v for k, v in row.items() if k not in leading},
        }
        for row in rows
    ]


def collect_drift_rows(runs_root: str | Path) -> list[dict[str, Any]]:
    """Read the per-layer drift scan from every ``<run>/eval`` and ``<run>/drift`` file.

    The drift curve over all checkpoints comes from ``evaluate --drift-only``,
    so both folders are read. Files without a ``"drift"`` entry are skipped.

    Args:
        runs_root: Folder that holds the run folders.

    Returns:
        One row per run, checkpoint, source (``"eval"`` or ``"drift"``) and
        hidden state, with ``DRIFT_COLUMNS``, sorted by run, step, source and
        layer.
    """
    rows = []
    for source in ("eval", "drift"):
        for path in sorted(Path(runs_root).glob(f"*/{source}/*.json")):
            result = json.loads(path.read_text(encoding="utf-8"))
            for layer, stats in (result.get("drift") or {}).items():
                rows.append(
                    {
                        "run": result.get("run"),
                        "checkpoint": result.get("checkpoint"),
                        "step": result.get("step"),
                        "source": source,
                        "layer": int(layer),
                        **{key: stats.get(key) for key in DRIFT_COLUMNS[5:]},
                    }
                )
    rows.sort(key=lambda r: (str(r["run"]), int(r["step"] or 0), r["source"], r["layer"]))
    return rows


def write_drift_by_layer(runs_root: str | Path) -> Path:
    """Write ``drift_by_layer.csv`` into ``runs_root`` (header only when there is no scan).

    Args:
        runs_root: Folder that holds the run folders.

    Returns:
        The path of the file written.
    """
    rows = collect_drift_rows(runs_root)
    path = Path(runs_root) / DRIFT_FILE
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=DRIFT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Wrote %d per-layer drift rows to %s", len(rows), path)
    return path


def to_markdown(rows: list[dict[str, Any]]) -> str:
    """Render rows as a Markdown table.

    Args:
        rows: Rows from ``collect_rows``.

    Returns:
        The table as text, or a one-line note when there are no rows.
    """
    if not rows:
        return "No evaluation files found.\n"
    columns = list(dict.fromkeys(key for row in rows for key in row))

    def cell(value: Any) -> str:
        """Format one value, with four decimals for floats."""
        if isinstance(value, float):
            return f"{value:.4f}"
        return "" if value is None else str(value)

    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    lines += ["| " + " | ".join(cell(row.get(c)) for c in columns) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def write_report(runs_root: str | Path) -> tuple[Path, Path]:
    """Write ``results.csv``, ``results.md`` and ``drift_by_layer.csv`` into ``runs_root``.

    Args:
        runs_root: Folder that holds the run folders.

    Returns:
        The paths of ``results.csv`` and ``results.md``. The path of
        ``drift_by_layer.csv`` (from ``write_drift_by_layer``) is logged.
    """
    root = Path(runs_root)
    rows = collect_rows(root)
    columns = list(dict.fromkeys(key for row in rows for key in row)) or BASE_COLUMNS
    csv_path, md_path = root / "results.csv", root / "results.md"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    md_path.write_text(to_markdown(rows), encoding="utf-8")
    logger.info("Wrote %d rows to %s and %s", len(rows), csv_path, md_path)
    write_drift_by_layer(root)
    return csv_path, md_path


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point for the results table."""
    parser = argparse.ArgumentParser(
        description="Collect evaluation results into one table, plus drift_by_layer.csv."
    )
    parser.add_argument("--runs", default="runs", help="Folder that holds the run folders.")
    args = parser.parse_args(argv)
    configure_logging()
    write_report(args.runs)


if __name__ == "__main__":
    main()
