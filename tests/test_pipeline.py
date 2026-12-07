# GenAI disclosure: Claude (Anthropic) generated this file. Brian Onieal reviewed it.
"""End-to-end tests on a tiny random model: sampling, losses, training, evaluation."""

import json
import logging
import random
from pathlib import Path

import pytest
import torch
import yaml

from gram_sdpo.analysis.report import collect_rows, to_markdown, write_report
from gram_sdpo.analysis.timing import format_summary, project_hours, read_timing_run
from gram_sdpo.data.data import toy_problems
from gram_sdpo.evaluation import evaluate as evaluate_module
from gram_sdpo.evaluation.evaluate import (
    checkpoint_folders,
    evaluate_checkpoint,
    load_or_build_probes,
)
from gram_sdpo.modeling.modeling import (
    base_model,
    enable_gradient_checkpointing,
    load_adapter_weights,
    load_student,
    resolve_dtype,
)
from gram_sdpo.modeling.rollout import Rollout, sample_responses, trim_at_end_token
from gram_sdpo.objectives.sdpo import (
    choose_solution,
    example_losses,
    forward_response,
    gram_distance,
)
from gram_sdpo.training import train as train_module
from gram_sdpo.training.train import (
    TRAINER_STATE_FILE,
    latest_checkpoint,
    train,
    train_step,
)


def always_correct(response: str, truth: str, finished: bool) -> bool:
    """Stand-in scorer so the tiny random model produces usable rollouts."""
    return True


def never_correct(response: str, truth: str, finished: bool) -> bool:
    """Stand-in scorer for the case where no rollout is correct."""
    return False


def perturb_adapters(model) -> None:
    """Give the LoRA B matrices nonzero values so the student differs from the base."""
    torch.manual_seed(1)
    for name, parameter in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(parameter, std=0.5)


def test_trim_at_end_token():
    """Tokens after the first end token are dropped and the end token is kept."""
    assert trim_at_end_token([5, 6, 1, 0, 0], {1}) == ([5, 6, 1], True)
    assert trim_at_end_token([5, 6, 7], {1}) == ([5, 6, 7], False)


def test_resolve_dtype():
    """'auto' means float32 on the CPU, and unknown names fail."""
    assert resolve_dtype("auto", torch.device("cpu")) == torch.float32
    assert resolve_dtype("bfloat16", torch.device("cpu")) == torch.bfloat16
    with pytest.raises(ValueError, match="Unknown dtype"):
        resolve_dtype("float8", torch.device("cpu"))


def test_sample_responses_shapes_and_limits(tiny_model, tiny_tokenizer):
    """Each prompt gets the requested number of rollouts within the token limit."""
    groups = sample_responses(
        tiny_model,
        tiny_tokenizer,
        ["ab", "abcdef", "a"],
        n_per_prompt=3,
        max_new_tokens=5,
        batch_size=2,
    )
    assert [len(group) for group in groups] == [3, 3, 3]
    for group in groups:
        for rollout in group:
            assert 1 <= len(rollout.token_ids) <= 5
            assert isinstance(rollout.text, str)


def test_sampling_halves_the_batch_when_the_gpu_runs_out_of_memory(
    tiny_model, tiny_tokenizer, monkeypatch
):
    """An out-of-memory error on a batch is retried with half as many prompts."""
    real_generate = tiny_model.generate
    batch_sizes = []

    def generate_with_small_memory(**kwargs):
        """Fail on any batch of more than two prompts, as a full GPU would."""
        batch_sizes.append(kwargs["input_ids"].shape[0])
        if kwargs["input_ids"].shape[0] > 2:
            raise torch.OutOfMemoryError("simulated")
        return real_generate(**kwargs)

    monkeypatch.setattr(tiny_model, "generate", generate_with_small_memory)
    groups = sample_responses(
        tiny_model, tiny_tokenizer, ["ab"] * 5, n_per_prompt=2, max_new_tokens=4, batch_size=4
    )
    assert [len(group) for group in groups] == [2] * 5
    assert batch_sizes == [4, 2, 2, 1]


def test_sampling_gives_up_when_a_single_prompt_does_not_fit(
    tiny_model, tiny_tokenizer, monkeypatch
):
    """With a batch of one there is nothing left to halve, so the error is raised."""

    def always_out_of_memory(**kwargs):
        """Fail every call."""
        raise torch.OutOfMemoryError("simulated")

    monkeypatch.setattr(tiny_model, "generate", always_out_of_memory)
    with pytest.raises(torch.OutOfMemoryError):
        sample_responses(tiny_model, tiny_tokenizer, ["ab"], 1, max_new_tokens=4, batch_size=1)


def test_choose_solution_follows_the_self_teacher_template():
    """A correct attempt is its own solution. A failed one borrows from its group."""
    group = [Rollout("wrong", [3], True), Rollout("right", [4], True)]
    rng = random.Random(0)
    assert choose_solution(group, [False, True], 1, rng) == ("right", "self")
    assert choose_solution(group, [False, True], 0, rng) == ("right", "group")
    assert choose_solution(group, [False, False], 0, rng) is None


def test_choose_solution_can_exclude_the_attempt_itself():
    """A correct attempt then gets another correct rollout, or nothing."""
    group = [Rollout("a", [3], True), Rollout("b", [4], True), Rollout("c", [5], True)]
    rng = random.Random(0)
    for _ in range(10):
        assert choose_solution(group, [True, True, False], 0, rng, True) == ("b", "group")
        assert choose_solution(group, [True, True, False], 1, rng, True) == ("a", "group")
    assert choose_solution(group, [True, False, False], 0, rng, True) is None
    assert choose_solution(group, [True, False, False], 1, rng, True) == ("a", "group")


def test_forward_response_aligns_logits_with_response_tokens(tiny_model):
    """Row t of the sliced logits is the prediction for response token t."""
    prompt, response = [5, 6, 7], [8, 9, 10, 11]
    logits, hidden = forward_response(tiny_model, prompt, response, [-1])
    full = tiny_model(input_ids=torch.tensor([prompt + response])).logits[0]
    assert logits.shape[0] == len(response)
    assert torch.allclose(logits[0], full[len(prompt) - 1])
    assert torch.allclose(logits[-1], full[len(prompt) + len(response) - 2])
    assert hidden[0].shape == (len(response), 32)


def test_regularizers_are_zero_before_training(tiny_model, tiny_tokenizer, tiny_config):
    """Fresh adapters are a no-op, so the student equals the base model."""
    tiny_config.loss.gram_weight = 1.0
    tiny_config.loss.kl_weight = 1.0
    losses = example_losses(
        tiny_model, tiny_tokenizer, tiny_config, "What is 1 + 2?", [10, 11, 12, 13], "abc"
    )
    assert losses["gram"].item() == pytest.approx(0.0, abs=1e-6)
    assert losses["kl"].item() == pytest.approx(0.0, abs=1e-6)
    assert losses["sdpo"].item() > 0


@pytest.mark.parametrize("gram_target", ["base", "teacher"])
def test_losses_are_finite_and_train_only_the_adapters(
    tiny_model, tiny_tokenizer, tiny_config, gram_target
):
    """After the student moves, every term is positive and only LoRA weights get gradients."""
    perturb_adapters(tiny_model)
    tiny_config.loss.gram_weight = 1.0
    tiny_config.loss.kl_weight = 1.0
    tiny_config.loss.gram_target = gram_target
    tiny_config.loss.gram_layers = [-1, 1]
    losses = example_losses(
        tiny_model, tiny_tokenizer, tiny_config, "What is 1 + 2?", [10, 11, 12, 13, 14], "abc"
    )
    assert all(torch.isfinite(value) for value in losses.values())
    assert losses["gram"].item() > 0 and losses["kl"].item() > 0
    expected = losses["sdpo"] + losses["gram"] + losses["kl"]
    assert losses["total"].item() == pytest.approx(expected.item(), rel=1e-5)
    losses["total"].backward()
    with_gradient = {n for n, p in tiny_model.named_parameters() if p.grad is not None}
    assert with_gradient and all("lora_" in name for name in with_gradient)


def count_checkpointed_calls(model) -> list[int]:
    """Wrap every layer's checkpoint function so each call adds one to the counter."""
    calls = [0]
    for module in model.modules():
        if getattr(module, "gradient_checkpointing", False):
            original = module._gradient_checkpointing_func

            def counted(*args, _original=original, **kwargs):
                """Count the call, then checkpoint as before."""
                calls[0] += 1
                return _original(*args, **kwargs)

            module._gradient_checkpointing_func = counted
    return calls


def test_gradient_checkpointing_keeps_the_loss_and_gradients(
    tiny_model, tiny_tokenizer, tiny_config
):
    """With checkpointing on, every loss term and every LoRA gradient is unchanged."""
    perturb_adapters(tiny_model)
    tiny_model.train()
    tiny_config.loss.gram_weight = 1.0
    tiny_config.loss.kl_weight = 1.0
    args = (tiny_model, tiny_tokenizer, tiny_config, "What is 1 + 2?", [10, 11, 12, 13, 14], "abc")

    def losses_and_gradients():
        """Run one example forward and backward, returning losses and LoRA gradients."""
        tiny_model.zero_grad(set_to_none=True)
        losses = example_losses(*args)
        losses["total"].backward()
        grads = {n: p.grad.clone() for n, p in tiny_model.named_parameters() if "lora_" in n}
        return {k: v.detach() for k, v in losses.items()}, grads

    losses_off, grads_off = losses_and_gradients()
    enable_gradient_checkpointing(tiny_model)
    calls = count_checkpointed_calls(tiny_model)
    losses_on, grads_on = losses_and_gradients()

    assert calls[0] > 0, "checkpointing never ran, so the comparison proves nothing"
    assert losses_on.keys() == losses_off.keys()
    for key in losses_off:
        assert torch.allclose(losses_on[key], losses_off[key]), key
    assert grads_on.keys() == grads_off.keys() and grads_off
    for name in grads_off:
        assert torch.allclose(grads_on[name], grads_off[name]), name


def test_sampling_is_unaffected_by_gradient_checkpointing(tiny_model, tiny_tokenizer):
    """Sampling runs in eval mode, so no layer is checkpointed and the KV cache stays on."""
    perturb_adapters(tiny_model)
    tiny_model.train()

    def sample():
        """Draw a fixed-seed batch of rollouts and return their token ids."""
        torch.manual_seed(0)
        groups = sample_responses(tiny_model, tiny_tokenizer, ["ab", "abc"], 2, max_new_tokens=6)
        return [[rollout.token_ids for rollout in group] for group in groups]

    before = sample()
    enable_gradient_checkpointing(tiny_model)
    calls = count_checkpointed_calls(tiny_model)
    step_lengths = []

    def record_step_length(module, args, kwargs):
        """Record how many new tokens each forward pass of the transformer receives."""
        input_ids = args[0] if args else kwargs["input_ids"]
        step_lengths.append(input_ids.shape[1])

    hook = tiny_model.get_base_model().transformer.register_forward_pre_hook(
        record_step_length, with_kwargs=True
    )
    try:
        after = sample()
    finally:
        hook.remove()

    assert after == before
    assert calls[0] == 0
    assert step_lengths[0] > 1 and set(step_lengths[1:]) == {1}, "generate() lost its KV cache"
    assert tiny_model.training


@pytest.mark.parametrize("enabled", [False, True])
def test_load_student_turns_on_gradient_checkpointing_only_when_asked(
    tiny_tokenizer, tiny_config, tmp_path, enabled
):
    """load_student checkpoints layers and turns off the model's cache only with the flag on."""
    from transformers import GPT2Config, GPT2LMHeadModel

    model_dir = tmp_path / "tiny"
    GPT2LMHeadModel(
        GPT2Config(vocab_size=len(tiny_tokenizer), n_positions=64, n_embd=32, n_layer=2, n_head=2)
    ).save_pretrained(model_dir)
    tiny_tokenizer.save_pretrained(model_dir)
    tiny_config.model.name = str(model_dir)
    tiny_config.model.gradient_checkpointing = enabled

    model, _, _ = load_student(tiny_config.model)
    flagged = [m for m in model.modules() if getattr(m, "gradient_checkpointing", False)]
    assert bool(flagged) is enabled
    assert model.config.use_cache is (not enabled)
    assert model.generation_config.use_cache is True


def test_example_losses_skips_unusable_examples(tiny_model, tiny_tokenizer, tiny_config):
    """A one-token response or an input past the context limit returns None."""
    assert example_losses(tiny_model, tiny_tokenizer, tiny_config, "q", [10], "abc") is None
    too_long = "a" * 600
    assert example_losses(tiny_model, tiny_tokenizer, tiny_config, "q", [10, 11], too_long) is None


def test_gram_distance_is_zero_for_the_base_model_and_positive_after_drift(
    tiny_model, tiny_tokenizer, tiny_config
):
    """Drift from the base model shows up in the Gram distance."""
    args = (tiny_model, tiny_tokenizer, tiny_config, "What is 1 + 2?", [10, 11, 12, 13, 14])
    assert gram_distance(*args) == pytest.approx(0.0, abs=1e-6)
    perturb_adapters(tiny_model)
    assert gram_distance(*args) > 0


def test_base_model_context_turns_adapters_off_and_back_on(tiny_model):
    """Inside the block the outputs are the base model's. Outside they are the student's."""
    ids = torch.tensor([[5, 6, 7, 8]])
    before = tiny_model(input_ids=ids).logits
    perturb_adapters(tiny_model)
    after = tiny_model(input_ids=ids).logits
    with base_model(tiny_model):
        inside = tiny_model(input_ids=ids).logits
    assert not torch.allclose(before, after)
    assert torch.allclose(before, inside, atol=1e-6)
    assert torch.allclose(after, tiny_model(input_ids=ids).logits)


def test_training_updates_adapters_and_writes_run_files(tiny_model, tiny_tokenizer, tiny_config):
    """Two SDPO steps change the adapter weights and leave a log and checkpoints."""
    tiny_config.loss.gram_weight = 1.0
    start = {n: p.detach().clone() for n, p in tiny_model.named_parameters() if "lora_" in n}
    run_dir = train(tiny_config, always_correct, tiny_model, tiny_tokenizer, toy_problems(8))
    changed = [
        n for n, p in tiny_model.named_parameters() if "lora_" in n and not torch.equal(p, start[n])
    ]
    assert changed
    records = [json.loads(line) for line in (run_dir / "train_log.jsonl").read_text().splitlines()]
    assert [record["step"] for record in records] == [1, 2]
    assert records[0]["attempts_trained"] == 4
    assert "loss_gram" in records[0]
    assert (run_dir / "config.yaml").exists()
    assert [p.name for p in checkpoint_folders(run_dir, ["all"])] == ["step-00001", "step-00002"]
    assert checkpoint_folders(run_dir, ["base", "final"])[1].name == "step-00002"


def test_training_resumes_from_the_newest_checkpoint(tiny_model, tiny_tokenizer, tiny_config):
    """A run cut off after two steps continues at step three with its weights restored."""
    problems = toy_problems(8)
    run_dir = train(tiny_config, always_correct, tiny_model, tiny_tokenizer, problems)
    after_two = {n: p.detach().clone() for n, p in tiny_model.named_parameters() if "lora_" in n}
    assert latest_checkpoint(run_dir).name == "step-00002"

    perturb_adapters(tiny_model)
    tiny_config.train.steps = 3
    seen: dict[str, bool] = {}

    def record_restored_weights(response: str, truth: str, finished: bool) -> bool:
        """Note, at the first scoring call, whether the weights were restored."""
        if not seen:
            seen["restored"] = all(
                torch.equal(p, after_two[n])
                for n, p in tiny_model.named_parameters()
                if "lora_" in n
            )
        return True

    train(tiny_config, record_restored_weights, tiny_model, tiny_tokenizer, problems, resume=True)
    assert seen["restored"]
    steps = [json.loads(x)["step"] for x in (run_dir / "train_log.jsonl").read_text().splitlines()]
    assert steps == [1, 2, 3]
    assert latest_checkpoint(run_dir).name == "step-00003"


def train_two_steps_at_cap(model, tokenizer, config, cap: int):
    """Train two steps with the given rollout cap, leaving a resumable checkpoint."""
    config.rollout.max_new_tokens = cap
    run_dir = train(config, always_correct, model, tokenizer, toy_problems(8))
    assert latest_checkpoint(run_dir) is not None
    return run_dir


def test_resume_refuses_a_changed_rollout_cap(tiny_model, tiny_tokenizer, tiny_config):
    """Resuming with a different rollout.max_new_tokens names both caps and leaves the run alone."""
    run_dir = train_two_steps_at_cap(tiny_model, tiny_tokenizer, tiny_config, 8)
    saved = (run_dir / "config.yaml").read_text()
    tiny_config.rollout.max_new_tokens = 6
    tiny_config.train.steps = 3
    with pytest.raises(ValueError, match=r"max_new_tokens=8.*asks for 6.*--force"):
        train(tiny_config, always_correct, tiny_model, tiny_tokenizer, toy_problems(8), resume=True)
    assert (run_dir / "config.yaml").read_text() == saved
    assert latest_checkpoint(run_dir).name == "step-00002"


def test_resume_treats_a_missing_cap_as_4096(tiny_model, tiny_tokenizer, tiny_config):
    """A saved config.yaml without rollout.max_new_tokens counts as the old 4096 default."""
    run_dir = train_two_steps_at_cap(tiny_model, tiny_tokenizer, tiny_config, 8)
    saved = yaml.safe_load((run_dir / "config.yaml").read_text())
    del saved["rollout"]["max_new_tokens"]
    (run_dir / "config.yaml").write_text(yaml.safe_dump(saved))
    tiny_config.train.steps = 3
    with pytest.raises(ValueError, match="max_new_tokens=4096"):
        train(tiny_config, always_correct, tiny_model, tiny_tokenizer, toy_problems(8), resume=True)


def test_resume_with_the_same_cap_continues(tiny_model, tiny_tokenizer, tiny_config):
    """The same rollout cap resumes as before."""
    run_dir = train_two_steps_at_cap(tiny_model, tiny_tokenizer, tiny_config, 8)
    tiny_config.train.steps = 3
    train(tiny_config, always_correct, tiny_model, tiny_tokenizer, toy_problems(8), resume=True)
    assert latest_checkpoint(run_dir).name == "step-00003"


def test_force_resumes_with_a_changed_cap(tiny_model, tiny_tokenizer, tiny_config):
    """--force resumes despite a changed cap and records the new one."""
    run_dir = train_two_steps_at_cap(tiny_model, tiny_tokenizer, tiny_config, 8)
    tiny_config.rollout.max_new_tokens = 6
    tiny_config.train.steps = 3
    train(
        tiny_config,
        always_correct,
        tiny_model,
        tiny_tokenizer,
        toy_problems(8),
        resume=True,
        force=True,
    )
    steps = [json.loads(x)["step"] for x in (run_dir / "train_log.jsonl").read_text().splitlines()]
    assert steps == [1, 2, 3]
    assert yaml.safe_load((run_dir / "config.yaml").read_text())["rollout"]["max_new_tokens"] == 6


def test_changed_cap_without_a_checkpoint_is_not_an_error(tiny_model, tiny_tokenizer, tiny_config):
    """With no resumable checkpoint there is nothing to protect, so a new cap just starts."""
    run_dir = Path(tiny_config.train.output_dir)
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump({"rollout": {"max_new_tokens": 4096}}))
    train(tiny_config, always_correct, tiny_model, tiny_tokenizer, toy_problems(8), resume=True)
    assert latest_checkpoint(run_dir).name == "step-00002"


def test_train_command_line_passes_force(monkeypatch, tmp_path):
    """--force reaches train()."""
    config_file = tmp_path / "c.yaml"
    config_file.write_text("{}", encoding="utf-8")
    captured = {}
    monkeypatch.setattr(train_module, "train", lambda config, **kwargs: captured.update(kwargs))
    train_module.main(
        [
            "--config",
            str(config_file),
            "--resume",
            "--force",
            "--override",
            f"train.output_dir={tmp_path / 'run'}",
        ]
    )
    assert captured == {"resume": True, "force": True}


def trainer_state_steps(run_dir) -> list[str]:
    """Names of the checkpoint folders that still hold a trainer state file."""
    folders = sorted((run_dir / "checkpoints").glob("step-*"))
    return [folder.name for folder in folders if (folder / TRAINER_STATE_FILE).exists()]


class MessageCollector(logging.Handler):
    """A log handler that keeps every message it receives."""

    def __init__(self) -> None:
        """Start with no messages."""
        super().__init__(level=logging.INFO)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        """Keep the formatted message."""
        self.messages.append(record.getMessage())


def test_only_the_newest_checkpoint_keeps_its_trainer_state(
    tiny_model, tiny_tokenizer, tiny_config
):
    """Three saves leave one trainer state, every adapter, and a run that still resumes."""
    tiny_config.train.steps = 3
    problems = toy_problems(8)
    train_logger = train_module.logger
    collector, old_level = MessageCollector(), train_logger.level
    train_logger.addHandler(collector)
    train_logger.setLevel(logging.INFO)
    try:
        run_dir = train(tiny_config, always_correct, tiny_model, tiny_tokenizer, problems)
    finally:
        train_logger.removeHandler(collector)
        train_logger.setLevel(old_level)

    folders = sorted((run_dir / "checkpoints").glob("step-*"))
    assert [f.name for f in folders] == ["step-00001", "step-00002", "step-00003"]
    assert all((f / "adapter_model.safetensors").exists() for f in folders)
    assert trainer_state_steps(run_dir) == ["step-00003"]
    assert not list(run_dir.glob("checkpoints/*/*.tmp"))
    removals = [m for m in collector.messages if m.startswith("Removed older trainer")]
    assert len(removals) == 3
    assert removals[0].endswith("none")
    assert "step-00001" in removals[1] and "step-00002" in removals[2]

    tiny_config.train.steps = 4
    train(tiny_config, always_correct, tiny_model, tiny_tokenizer, problems, resume=True)
    steps = [json.loads(x)["step"] for x in (run_dir / "train_log.jsonl").read_text().splitlines()]
    assert steps == [1, 2, 3, 4]
    assert trainer_state_steps(run_dir) == ["step-00004"]
    assert len(list((run_dir / "checkpoints").glob("step-*/adapter_model.safetensors"))) == 4


def test_keep_all_trainer_states_keeps_every_one(tiny_model, tiny_tokenizer, tiny_config):
    """With the flag on, no trainer state is deleted."""
    tiny_config.train.steps = 3
    tiny_config.train.keep_all_trainer_states = True
    run_dir = train(tiny_config, always_correct, tiny_model, tiny_tokenizer, toy_problems(8))
    assert trainer_state_steps(run_dir) == ["step-00001", "step-00002", "step-00003"]


def test_a_crash_while_saving_leaves_the_older_trainer_state(
    tiny_model, tiny_tokenizer, tiny_config, monkeypatch
):
    """If the trainer state write dies after the adapter is saved, the older state survives."""
    real_save = torch.save

    def crash_on_second_save(obj, path, *args, **kwargs):
        """Leave a truncated file for step 2's trainer state, then fail like a killed process."""
        if "step-00002" in str(path):
            Path(path).write_bytes(b"truncated")
            raise RuntimeError("simulated crash")
        return real_save(obj, path, *args, **kwargs)

    monkeypatch.setattr(train_module.torch, "save", crash_on_second_save)
    with pytest.raises(RuntimeError, match="simulated crash"):
        train(tiny_config, always_correct, tiny_model, tiny_tokenizer, toy_problems(8))

    run_dir = Path(tiny_config.train.output_dir)
    newer = run_dir / "checkpoints" / "step-00002"
    assert (newer / "adapter_model.safetensors").exists()
    assert not (newer / TRAINER_STATE_FILE).exists()
    assert trainer_state_steps(run_dir) == ["step-00001"]
    assert latest_checkpoint(run_dir).name == "step-00001"


def test_resume_with_no_checkpoint_starts_from_step_one(tiny_model, tiny_tokenizer, tiny_config):
    """Asking to resume an empty run folder is the same as a fresh start."""
    run_dir = train(
        tiny_config, always_correct, tiny_model, tiny_tokenizer, toy_problems(8), resume=True
    )
    first = json.loads((run_dir / "train_log.jsonl").read_text().splitlines()[0])
    assert first["step"] == 1
    assert first["sampled_tokens_per_second"] > 0


def test_training_skips_questions_with_no_correct_rollout(tiny_model, tiny_tokenizer, tiny_config):
    """With no correct rollout there is no solution, so nothing is trained."""
    start = {n: p.detach().clone() for n, p in tiny_model.named_parameters() if "lora_" in n}
    run_dir = train(tiny_config, never_correct, tiny_model, tiny_tokenizer, toy_problems(8))
    assert all(torch.equal(p, start[n]) for n, p in tiny_model.named_parameters() if "lora_" in n)
    record = json.loads((run_dir / "train_log.jsonl").read_text().splitlines()[0])
    assert record["attempts_trained"] == 0
    assert record["questions_without_solution"] == 2


def test_training_tells_the_scorer_whether_each_rollout_finished(
    tiny_model, tiny_tokenizer, tiny_config
):
    """A scorer that returns ``finished`` gives the share of rollouts not cut off."""
    run_dir = train(
        tiny_config,
        lambda response, truth, finished: finished,
        tiny_model,
        tiny_tokenizer,
        toy_problems(8),
    )
    record = json.loads((run_dir / "train_log.jsonl").read_text().splitlines()[0])
    assert record["train_accuracy"] == pytest.approx(1 - record["unfinished_fraction"])


def every_other_correct():
    """A stand-in scorer that marks the first, third, ... call correct.

    With two rollouts per question, each group then has one correct attempt
    (its own solution) and one failed attempt (which borrows from the group).
    """
    calls = {"n": 0}

    def score(response: str, truth: str, finished: bool) -> bool:
        """Alternate correct and wrong, starting with correct."""
        calls["n"] += 1
        return calls["n"] % 2 == 1

    return score


def run_one_step(model, tokenizer, config) -> dict[str, float]:
    """Run train_step once on two toy questions."""
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config.train.learning_rate)
    return train_step(
        model,
        tokenizer,
        optimizer,
        config,
        toy_problems(2),
        every_other_correct(),
        random.Random(0),
        torch.Generator().manual_seed(0),
    )


def test_train_step_logs_where_solutions_came_from(tiny_model, tiny_tokenizer, tiny_config):
    """Each attempt given an s is counted once by source, and s's length is logged."""
    metrics = run_one_step(tiny_model, tiny_tokenizer, tiny_config)
    assert metrics["solutions_from_self"] == 2
    assert metrics["solutions_from_group"] == 2
    assert metrics["solutions_from_self"] + metrics["solutions_from_group"] == 4
    assert metrics["questions_without_solution"] == 0
    assert metrics["mean_solution_tokens"] > 0
    assert metrics["max_teacher_input_tokens"] > metrics["mean_solution_tokens"]
    assert metrics["attempts_skipped_context"] == 0


def test_train_step_can_exclude_own_solutions(tiny_model, tiny_tokenizer, tiny_config):
    """With one correct attempt per group, only the failed attempts are trained on."""
    tiny_config.loss.solution_excludes_self = True
    metrics = run_one_step(tiny_model, tiny_tokenizer, tiny_config)
    assert metrics["solutions_from_self"] == 0
    assert metrics["solutions_from_group"] == 2
    assert metrics["attempts_trained"] == 2


def test_train_step_counts_attempts_skipped_for_context(tiny_model, tiny_tokenizer, tiny_config):
    """When no self-teacher input fits the context, every attempt is counted and none trained."""
    tiny_model.config.n_positions = 10
    metrics = run_one_step(tiny_model, tiny_tokenizer, tiny_config)
    assert metrics["attempts_skipped_context"] == 4
    assert metrics["attempts_trained"] == 0


def test_evaluation_report_and_checkpoint_reload(tiny_model, tiny_tokenizer, tiny_config, tmp_path):
    """A trained checkpoint can be reloaded, evaluated, and reported."""
    run_dir = train(tiny_config, always_correct, tiny_model, tiny_tokenizer, toy_problems(8))
    heldout = toy_problems(12)[8:]
    probes = load_or_build_probes(tiny_model, tiny_tokenizer, tiny_config, heldout)
    assert load_or_build_probes(tiny_model, tiny_tokenizer, tiny_config, heldout) == probes

    trained = {n: p.detach().clone() for n, p in tiny_model.named_parameters() if "lora_" in n}
    perturb_adapters(tiny_model)
    load_adapter_weights(tiny_model, checkpoint_folders(run_dir, ["final"])[0])
    assert all(torch.equal(p, trained[n]) for n, p in tiny_model.named_parameters() if "lora_" in n)

    results = evaluate_checkpoint(
        tiny_model, tiny_tokenizer, tiny_config, {"heldout": heldout}, probes, always_correct
    )
    metrics = results["benchmarks"]["heldout"]
    assert metrics["acc_at_k"] == 1.0 and metrics["pass_at_k"] == 1.0
    assert metrics["problems"] == 4 and metrics["k"] == 2
    assert results["gram_distance"] >= 0

    results.update(
        run="run", checkpoint="step-00002", step=2, seed=0, gram_weight=0.0, kl_weight=0.0
    )
    eval_dir = run_dir / "eval"
    eval_dir.mkdir()
    (eval_dir / "step-00002.json").write_text(json.dumps(results), encoding="utf-8")
    rows = collect_rows(run_dir.parent)
    assert rows[0]["heldout_acc_at_k"] == 1.0
    assert "heldout_acc_at_k" in to_markdown(rows)
    csv_path, md_path = write_report(run_dir.parent)
    assert csv_path.exists() and md_path.exists()


def test_drift_only_skips_the_benchmarks_and_writes_to_its_own_folder(
    monkeypatch, tiny_model, tiny_tokenizer, tiny_config
):
    """--drift-only measures Gram distance per checkpoint and leaves eval/ alone."""
    run_dir = train(tiny_config, always_correct, tiny_model, tiny_tokenizer, toy_problems(8))
    tiny_config.eval.benchmarks = ["heldout", "aime24"]  # must not be loaded or sampled
    monkeypatch.setattr(evaluate_module, "load_config", lambda path, overrides: tiny_config)
    monkeypatch.setattr(
        evaluate_module, "load_student", lambda model_config: (tiny_model, tiny_tokenizer, None)
    )
    monkeypatch.setattr(
        evaluate_module, "load_problems", lambda name: toy_problems(12) if name == "toy" else 1 / 0
    )
    evaluate_module.main(["--config", "unused.yaml", "--checkpoints", "all", "--drift-only"])

    assert not (run_dir / "eval").exists()
    files = sorted((run_dir / "drift").glob("*.json"))
    assert [f.stem for f in files] == ["step-00001", "step-00002"]
    for path in files:
        results = json.loads(path.read_text(encoding="utf-8"))
        assert results["benchmarks"] == {}
        assert results["gram_distance"] > 0
        assert results["checkpoint"] == path.stem
        n_states = tiny_model.get_base_model().config.n_layer + 1
        assert set(results["drift"]) == {str(i) for i in range(n_states)}
        fields = {"gram", "gram_std", "cka", "cka_std"}
        assert all(set(entry) == fields for entry in results["drift"].values())
    assert collect_rows(run_dir.parent) == []  # the results table reads eval/ only

    # Drift samples nothing, so a different evaluation budget does not block a rerun.
    tiny_config.eval.max_new_tokens = 16
    evaluate_module.main(["--config", "unused.yaml", "--checkpoints", "all", "--drift-only"])
    assert not any((run_dir / "drift").glob("*/"))  # no sample folders


def test_report_handles_a_folder_with_no_results(tmp_path):
    """An empty runs folder gives a note instead of an error."""
    assert collect_rows(tmp_path) == []
    assert "No evaluation files" in to_markdown([])


def test_train_command_line_accepts_several_overrides(monkeypatch, tmp_path):
    """One --override flag can carry several settings, and --resume is passed on."""
    config_file = tmp_path / "c.yaml"
    config_file.write_text("{}", encoding="utf-8")
    captured = {}

    def fake_train(config, resume=False, force=False):
        """Record what the command line asked for instead of training."""
        captured.update(config=config, resume=resume, force=force)

    monkeypatch.setattr(train_module, "train", fake_train)
    train_module.main(
        [
            "--config",
            str(config_file),
            "--resume",
            "--override",
            "loss.gram_weight=0.1",
            f"train.output_dir={tmp_path / 'run'}",
            "--override",
            "train.steps=3",
        ]
    )
    assert captured["resume"] is True
    assert captured["force"] is False
    assert captured["config"].loss.gram_weight == 0.1
    assert captured["config"].train.steps == 3
    assert captured["config"].train.output_dir == str(tmp_path / "run")


def test_timing_summary_scales_one_step_to_the_plan(tiny_model, tiny_tokenizer, tiny_config):
    """A measured step is scaled by question visits for training and by samples for evaluation."""
    run_dir = train(tiny_config, always_correct, tiny_model, tiny_tokenizer, toy_problems(8))
    metrics = read_timing_run(run_dir)
    assert metrics["questions"] == 2 and metrics["attempts"] == 4

    metrics.update(seconds=900.0, sampling_seconds=580.0)
    plan = tiny_config
    plan.train.steps, plan.train.questions_per_step = 100, 16
    plan.data.heldout_size, plan.eval.max_problems = 200, 100
    plan.eval.benchmarks, plan.eval.samples_per_problem = ["heldout", "aime24", "amc23"], 16
    hours = project_hours(metrics, plan)
    assert hours["train_hours"] == pytest.approx(100 * 16 * (900 / 2) / 3600)
    assert hours["eval_hours"] == pytest.approx(170 * 16 * (580 / 4) / 3600)
    summary = format_summary("timing_x", metrics, hours)
    assert "projected: one training run" in summary
    assert f"~{4 * hours['train_hours'] + 9 * hours['eval_hours']:.0f} hours" in summary


def test_timing_summary_reads_a_log_without_the_solution_keys():
    """A log line written before the solution metrics existed still prints."""
    old_line = {
        "train_accuracy": 0.25,
        "mean_response_tokens": 4000.0,
        "mean_epistemic_tokens": 3.0,
        "unfinished_fraction": 0.97,
        "questions_without_solution": 14.0,
        "attempts_trained": 16.0,
        "sampling_seconds": 580.0,
        "sampled_tokens_per_second": 900.0,
        "peak_gpu_gb": 30.0,
        "seconds": 900.0,
        "step": 1,
        "questions": 16,
        "attempts": 128,
    }
    summary = format_summary("timing_old", old_line, {"train_hours": 1.0, "eval_hours": 1.0})
    assert "14 of 16 questions" in summary
    assert "solutions from own attempt / from group: 0 / 0" in summary
    assert "mean solution tokens" in summary
    assert "longest teacher input" in summary


def test_timing_summary_handles_a_run_with_no_log(tmp_path):
    """A run folder that has not logged a step yet is reported as missing, not as an error."""
    assert read_timing_run(tmp_path) is None
