# GenAI disclosure: Claude (Anthropic) generated this file. Not yet reviewed by a person.
"""Tests for the per-layer drift scan: layer_drift, its summary, and the report files."""

import csv
import json
import math
from pathlib import Path

import pytest
import torch
import yaml

from gram_sdpo.analysis.report import DRIFT_COLUMNS, collect_rows, write_report
from gram_sdpo.data.data import toy_problems
from gram_sdpo.evaluation import evaluate as evaluate_module
from gram_sdpo.evaluation.evaluate import summarize_drift
from gram_sdpo.objectives.sdpo import hidden_state_count, layer_drift

QUESTION = "What is 1 + 2?"
RESPONSE = [10, 11, 12, 13, 14, 15, 16, 17]
DRIFT_FIELDS = {"gram", "gram_std", "cka", "cka_std"}


def perturb_adapters(model) -> None:
    """Give the LoRA B matrices nonzero values so the student differs from the base."""
    torch.manual_seed(1)
    for name, parameter in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(parameter, std=0.5)


def test_hidden_state_count_matches_the_model_output(tiny_model):
    """The count from the config (through the PEFT wrapper) is what the model returns."""
    output = tiny_model(input_ids=torch.tensor([[5, 6, 7]]), output_hidden_states=True)
    n_layer = tiny_model.get_base_model().config.n_layer
    assert hidden_state_count(tiny_model) == len(output.hidden_states) == n_layer + 1


def test_layer_drift_has_one_entry_per_hidden_state_and_no_drift_before_training(
    tiny_model, tiny_tokenizer, tiny_config
):
    """Untrained adapter: student == base, so CKA is 1 and Gram distance 0 at every state."""
    drift = layer_drift(tiny_model, tiny_tokenizer, tiny_config, QUESTION, RESPONSE)
    n_layer = tiny_model.get_base_model().config.n_layer
    assert sorted(drift) == list(range(n_layer + 1))
    for gram, cka in drift.values():
        assert gram == pytest.approx(0.0, abs=1e-6)
        assert cka == pytest.approx(1.0, abs=1e-6)

    perturb_adapters(tiny_model)
    gram, cka = layer_drift(tiny_model, tiny_tokenizer, tiny_config, QUESTION, RESPONSE)[n_layer]
    assert gram > 0 and cka < 1


def test_layer_drift_runs_the_model_twice_per_probe(tiny_model, tiny_tokenizer, tiny_config):
    """One student pass and one base pass per probe, not one per layer."""
    calls = []
    handle = tiny_model.register_forward_hook(lambda *_: calls.append(1))
    try:
        for _ in range(3):
            layer_drift(tiny_model, tiny_tokenizer, tiny_config, QUESTION, RESPONSE)
    finally:
        handle.remove()
    assert len(calls) == 6


def test_layer_drift_gives_nan_cka_on_a_probe_too_short_for_it(
    tiny_model, tiny_tokenizer, tiny_config
):
    """CKA needs 4 tokens; a 3-token probe still gets a Gram value."""
    drift = layer_drift(tiny_model, tiny_tokenizer, tiny_config, QUESTION, [10, 11, 12])
    assert all(
        math.isnan(cka) and gram == pytest.approx(0.0, abs=1e-6) for gram, cka in drift.values()
    )


def test_summarize_drift_averages_over_probes_with_population_std():
    """Mean and population std per layer; non-finite values are left out."""
    per_probe = [{0: (1.0, 0.5), 1: (0.0, float("nan"))}, {0: (3.0, 0.7), 1: (2.0, float("nan"))}]
    summary = summarize_drift(per_probe)
    assert summary["0"] == pytest.approx({"gram": 2.0, "gram_std": 1.0, "cka": 0.6, "cka_std": 0.1})
    assert summary["1"] == {"gram": 1.0, "gram_std": 1.0, "cka": None, "cka_std": None}
    assert summarize_drift([]) == {}


def test_evaluate_command_saves_the_drift_entry(
    monkeypatch, tiny_model, tiny_tokenizer, tiny_config
):
    """A normal evaluation writes drift for every hidden state into the result JSON."""
    heldout = toy_problems(12)[8:]
    config_file = tiny_config.train.output_dir + ".yaml"
    Path(config_file).write_text(yaml.safe_dump(tiny_config.to_dict()), encoding="utf-8")
    monkeypatch.setattr(
        evaluate_module, "load_student", lambda _: (tiny_model, tiny_tokenizer, None)
    )
    monkeypatch.setattr(
        evaluate_module, "benchmark_problems", lambda _: ({"heldout": heldout}, heldout)
    )
    evaluate_module.main(["--config", config_file, "--checkpoints", "base"])

    saved = json.loads((Path(tiny_config.train.output_dir) / "eval" / "base.json").read_text())
    n_layer = tiny_model.get_base_model().config.n_layer
    assert set(saved["drift"]) == {str(i) for i in range(n_layer + 1)}
    assert all(set(entry) == DRIFT_FIELDS for entry in saved["drift"].values())
    assert saved["drift"][str(n_layer)]["cka"] == pytest.approx(1.0, abs=1e-6)
    assert "gram_distance" in saved


def drift_entry(n_states: int, cka: float) -> dict:
    """A hand-made drift entry whose CKA at state i is cka + i / 100."""
    return {
        str(i): {"gram": 0.1 * i, "gram_std": 0.0, "cka": cka + i / 100, "cka_std": 0.01}
        for i in range(n_states)
    }


def write_result(folder: Path, name: str, step: int, run: str, drift: dict | None) -> None:
    """Write one result file as evaluate does, with or without a drift entry."""
    folder.mkdir(parents=True, exist_ok=True)
    result = {"run": run, "checkpoint": name, "step": step, "benchmarks": {}, "gram_distance": 0.0}
    if drift is not None:
        result["drift"] = drift
    (folder / f"{name}.json").write_text(json.dumps(result), encoding="utf-8")


def test_report_adds_cka_columns_and_the_per_layer_csv(tmp_path):
    """CKA at the last and anchored states in the main table; all layers in drift_by_layer.csv."""
    anchored = tmp_path / "anchored"
    anchored.mkdir()
    (anchored / "config.yaml").write_text(yaml.safe_dump({"loss": {"gram_layers": [-2, -1]}}))
    write_result(anchored / "eval", "base", 0, "anchored", drift_entry(4, 0.5))
    write_result(anchored / "drift", "step-00010", 10, "anchored", drift_entry(4, 0.4))
    write_result(anchored / "drift", "step-00020", 20, "anchored", None)  # old: skipped
    write_result(tmp_path / "old" / "eval", "base", 0, "old", None)  # no config.yaml, no drift

    rows = {row["run"]: row for row in collect_rows(tmp_path)}
    assert rows["anchored"]["cka_final"] == pytest.approx(0.53)
    assert rows["anchored"]["cka_layer_2"] == pytest.approx(0.52)  # -2 of 4 states
    assert "cka_layer_3" not in rows["anchored"]  # the last state is cka_final
    assert rows["old"]["cka_final"] is None and rows["old"]["cka_layer_2"] is None

    csv_path, _ = write_report(tmp_path)
    with csv_path.open(encoding="utf-8") as handle:
        table = {row["run"]: row for row in csv.DictReader(handle)}
    assert table["old"]["cka_final"] == "" and table["old"]["cka_layer_2"] == ""
    assert float(table["anchored"]["cka_final"]) == pytest.approx(0.53)

    with (tmp_path / "drift_by_layer.csv").open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == DRIFT_COLUMNS
        drift_rows = list(reader)
    keys = [(r["checkpoint"], r["source"], r["layer"]) for r in drift_rows]
    assert keys == [("base", "eval", str(i)) for i in range(4)] + [
        ("step-00010", "drift", str(i)) for i in range(4)
    ]
    assert float(drift_rows[-1]["cka"]) == pytest.approx(0.43)
