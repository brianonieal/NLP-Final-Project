# GenAI disclosure: Claude (Anthropic) generated this file. Not yet reviewed by a person.
"""Tests for the longer evaluation budget.

Covers the recorded settings, the budget check, saved samples with
per-benchmark resume, the truncation curve, and the report columns.
"""

import csv
import json
from pathlib import Path

import pytest
import yaml

from gram_sdpo.analysis import budget_curve
from gram_sdpo.analysis.report import collect_rows
from gram_sdpo.data.data import toy_problems
from gram_sdpo.evaluation import evaluate as evaluate_module
from gram_sdpo.evaluation.evaluate import (
    BudgetMismatchError,
    evaluate_checkpoint,
    load_or_build_probes,
)
from gram_sdpo.utils.samples import is_complete, read_samples, samples_file, write_samples

SETTING_KEYS = {"max_new_tokens", "samples_per_problem", "temperature", "top_p", "top_k"}
SAMPLE_KEYS = {"problem", "sample", "tokens", "finished", "correct", "epistemic", "text"}


def always_correct(response: str, truth: str, finished: bool) -> bool:
    """Stand-in scorer so the tiny random model has correct samples."""
    return True


@pytest.fixture
def heldout():
    """Four toy problems used as every benchmark."""
    return toy_problems(12)[8:]


@pytest.fixture
def count_sampling(monkeypatch):
    """Count the prompts each sampling call receives, and still sample."""
    calls: list[int] = []
    real = evaluate_module.sample_responses

    def counting(model, tokenizer, prompts, **kwargs):
        """Record the call, then sample for real."""
        calls.append(len(prompts))
        return real(model, tokenizer, prompts, **kwargs)

    monkeypatch.setattr(evaluate_module, "sample_responses", counting)
    return calls


def run_main(monkeypatch, tiny_model, tiny_tokenizer, tiny_config, heldout, *flags):
    """Run the evaluate command on the tiny model, with the config written to YAML."""
    config_file = tiny_config.train.output_dir + ".yaml"
    with open(config_file, "w", encoding="utf-8") as handle:
        yaml.safe_dump(tiny_config.to_dict(), handle)
    monkeypatch.setattr(
        evaluate_module, "load_student", lambda _: (tiny_model, tiny_tokenizer, None)
    )
    monkeypatch.setattr(
        evaluate_module, "benchmark_problems", lambda _: ({"heldout": heldout}, heldout)
    )
    evaluate_module.main(["--config", config_file, "--checkpoints", "base", *flags])


def test_results_record_the_sampling_settings(tiny_model, tiny_tokenizer, tiny_config, heldout):
    """Every result carries the budget, k, and sampling parameters it was made with."""
    probes = load_or_build_probes(tiny_model, tiny_tokenizer, tiny_config, heldout)
    results = evaluate_checkpoint(
        tiny_model, tiny_tokenizer, tiny_config, {"heldout": heldout}, probes, always_correct
    )
    assert SETTING_KEYS <= results.keys()
    assert results["max_new_tokens"] == tiny_config.eval.max_new_tokens
    assert results["samples_per_problem"] == tiny_config.eval.samples_per_problem
    assert results["top_k"] == tiny_config.eval.top_k
    assert results["benchmarks"]["heldout"]["k"] == 2
    assert results["benchmarks"]["heldout"]["problems"] == 4


def test_samples_are_saved_one_line_each(
    tiny_model, tiny_tokenizer, tiny_config, heldout, tmp_path
):
    """Each benchmark gets one gzipped JSONL file with one line per sample and no temp files."""
    results = evaluate_checkpoint(
        tiny_model,
        tiny_tokenizer,
        tiny_config,
        {"heldout": heldout},
        [],
        always_correct,
        samples_dir=tmp_path / "base",
    )
    records = read_samples(samples_file(tmp_path / "base", "heldout"))
    assert len(records) == 4 * 2
    assert all(SAMPLE_KEYS <= record.keys() for record in records)
    assert all(record["correct"] for record in records)
    assert all(record["tokens"] <= tiny_config.eval.max_new_tokens for record in records)
    assert [p.name for p in (tmp_path / "base").iterdir()] == ["heldout.jsonl.gz"]
    assert results["benchmarks"]["heldout"]["acc_at_k"] == 1.0


def test_an_interrupted_evaluation_resumes_per_benchmark(
    tiny_model, tiny_tokenizer, tiny_config, heldout, tmp_path, monkeypatch, count_sampling
):
    """A benchmark saved before a crash is not sampled again, and a temp file is ignored."""
    benchmarks = {"first": heldout, "second": heldout[:2]}
    samples_dir = tmp_path / "base"
    real = evaluate_module.sample_benchmark

    def crash_on_second(model, tokenizer, config, problems, *args):
        """Sample the first benchmark, then fail like a killed job."""
        if len(problems) == 2:
            raise KeyboardInterrupt
        return real(model, tokenizer, config, problems, *args)

    monkeypatch.setattr(evaluate_module, "sample_benchmark", crash_on_second)
    with pytest.raises(KeyboardInterrupt):
        evaluate_checkpoint(
            tiny_model,
            tiny_tokenizer,
            tiny_config,
            benchmarks,
            [],
            always_correct,
            samples_dir=samples_dir,
        )
    assert samples_file(samples_dir, "first").exists()
    assert not samples_file(samples_dir, "second").exists()
    first = read_samples(samples_file(samples_dir, "first"))
    # A leftover partial file from the killed job must not count as complete.
    (samples_dir / "second.jsonl.gz.tmp.99").write_bytes(b"partial")

    monkeypatch.setattr(evaluate_module, "sample_benchmark", real)
    count_sampling.clear()
    results = evaluate_checkpoint(
        tiny_model,
        tiny_tokenizer,
        tiny_config,
        benchmarks,
        [],
        always_correct,
        samples_dir=samples_dir,
    )
    assert count_sampling == [2]  # only "second" was sampled
    assert read_samples(samples_file(samples_dir, "first")) == first
    assert results["benchmarks"]["first"]["acc_at_k"] == 1.0
    assert results["benchmarks"]["second"]["problems"] == 2

    count_sampling.clear()
    evaluate_checkpoint(
        tiny_model,
        tiny_tokenizer,
        tiny_config,
        benchmarks,
        [],
        always_correct,
        samples_dir=samples_dir,
    )
    assert count_sampling == []  # everything was reused


def test_saved_samples_with_other_settings_are_sampled_again(
    tiny_model, tiny_tokenizer, tiny_config, heldout, tmp_path, count_sampling
):
    """A file made with another budget or k is replaced, and resume=False always resamples."""
    samples_dir = tmp_path / "base"
    evaluate_checkpoint(
        tiny_model,
        tiny_tokenizer,
        tiny_config,
        {"heldout": heldout},
        [],
        always_correct,
        samples_dir=samples_dir,
    )
    path = samples_file(samples_dir, "heldout")
    assert is_complete(read_samples(path), 4, 2, 8)

    for change in ("max_new_tokens", "samples_per_problem"):
        count_sampling.clear()
        setattr(tiny_config.eval, change, getattr(tiny_config.eval, change) + 1)
        evaluate_checkpoint(
            tiny_model,
            tiny_tokenizer,
            tiny_config,
            {"heldout": heldout},
            [],
            always_correct,
            samples_dir=samples_dir,
        )
        assert count_sampling == [4]
    assert is_complete(read_samples(path), 4, 3, 9)

    count_sampling.clear()
    evaluate_checkpoint(
        tiny_model,
        tiny_tokenizer,
        tiny_config,
        {"heldout": heldout},
        [],
        always_correct,
        samples_dir=samples_dir,
        resume=False,
    )
    assert count_sampling == [4]


def test_command_refuses_a_result_with_another_budget(
    monkeypatch, tiny_model, tiny_tokenizer, tiny_config, heldout
):
    """An old result (no key means 4096) stops the run, --force replaces it, and a match skips."""
    eval_dir = Path(tiny_config.train.output_dir) / "eval"
    eval_dir.mkdir(parents=True)
    old = {"benchmarks": {}, "gram_distance": 0.0, "checkpoint": "base"}
    (eval_dir / "base.json").write_text(json.dumps(old), encoding="utf-8")

    with pytest.raises(BudgetMismatchError, match="max_new_tokens=4096"):
        run_main(monkeypatch, tiny_model, tiny_tokenizer, tiny_config, heldout)
    assert json.loads((eval_dir / "base.json").read_text()) == old

    run_main(monkeypatch, tiny_model, tiny_tokenizer, tiny_config, heldout, "--force")
    saved = json.loads((eval_dir / "base.json").read_text())
    assert saved["max_new_tokens"] == 8 and SETTING_KEYS <= saved.keys()
    assert samples_file(eval_dir / "base", "heldout").exists()

    # Same budget now: the result is skipped without error.
    before = (eval_dir / "base.json").read_text()
    run_main(monkeypatch, tiny_model, tiny_tokenizer, tiny_config, heldout)
    assert (eval_dir / "base.json").read_text() == before

    tiny_config.eval.max_new_tokens = 16
    with pytest.raises(BudgetMismatchError, match="max_new_tokens=8"):
        run_main(monkeypatch, tiny_model, tiny_tokenizer, tiny_config, heldout)


def record(problem, sample, tokens, finished, correct, budget):
    """Build one hand-made sample record."""
    return {
        "problem": problem,
        "sample": sample,
        "tokens": tokens,
        "finished": finished,
        "correct": correct,
        "epistemic": 0,
        "max_new_tokens": budget,
        "text": "",
    }


def test_budget_curve_on_hand_made_samples(tmp_path, capsys):
    """Caps count only samples that finished within them, and skip caps above the budget."""
    samples_dir = tmp_path / "run" / "eval" / "base"
    write_samples(
        samples_file(samples_dir, "aime24"),
        [
            record(0, 0, 3000, True, True, 32768),
            record(0, 1, 10000, True, True, 32768),
            record(1, 0, 32768, False, False, 32768),
            record(1, 1, 20000, True, False, 32768),
        ],
    )
    write_samples(samples_file(samples_dir, "amc23"), [record(0, 0, 18000, True, True, 20000)])

    rows = budget_curve.budget_rows(samples_dir)
    table = {(r["benchmark"], r["cap"]): (r["acc_at_k"], r["unfinished_fraction"]) for r in rows}
    assert table == {
        ("aime24", 4096): (0.25, 0.75),
        ("aime24", 8192): (0.25, 0.75),
        ("aime24", 16384): (0.5, 0.5),
        ("aime24", 24576): (0.5, 0.25),
        ("aime24", 32768): (0.5, 0.25),
        ("amc23", 4096): (0.0, 1.0),
        ("amc23", 8192): (0.0, 1.0),
        ("amc23", 16384): (0.0, 1.0),
        ("amc23", 20000): (1.0, 0.0),
    }

    budget_curve.main(["--run", str(tmp_path / "run"), "--checkpoint", "base"])
    assert "aime24" in capsys.readouterr().out
    with (samples_dir / budget_curve.CSV_NAME).open(encoding="utf-8") as handle:
        written = list(csv.DictReader(handle))
    assert len(written) == 9 and written[0]["cap"] == "4096"


def test_report_has_unfinished_fraction_and_budget_columns(tmp_path):
    """Rows carry max_new_tokens (4096 for old files) and each benchmark's unfinished share."""
    for run, extra in (("new", {"max_new_tokens": 32768}), ("old", {})):
        eval_dir = tmp_path / run / "eval"
        (eval_dir / "base").mkdir(parents=True)
        write_samples(samples_file(eval_dir / "base", "heldout"), [])
        result = {
            "run": run,
            "checkpoint": "base",
            "step": 0,
            "benchmarks": {"heldout": {"acc_at_k": 0.5, "unfinished_fraction": 0.25}},
            **extra,
        }
        (eval_dir / "base.json").write_text(json.dumps(result), encoding="utf-8")
    rows = {row["run"]: row for row in collect_rows(tmp_path)}
    assert set(rows) == {"new", "old"}
    assert rows["new"]["max_new_tokens"] == 32768
    assert rows["old"]["max_new_tokens"] == 4096
    assert rows["new"]["heldout_unfinished_fraction"] == 0.25
