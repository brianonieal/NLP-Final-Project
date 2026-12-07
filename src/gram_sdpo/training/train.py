# GenAI disclosure: Claude (Anthropic) generated this file. Brian Onieal reviewed it.
"""The SDPO training loop.

Each step samples questions, lets the student attempt each one several times,
checks the answers, and trains on every attempt whose group has a correct
rollout. Run it with ``python -m gram_sdpo.training.train --config configs/<file>.yaml``.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import yaml

from gram_sdpo.config import Config, load_config
from gram_sdpo.data.data import (
    Problem,
    load_problems,
    render_prompt,
    split_train_heldout,
    student_messages,
)
from gram_sdpo.modeling.modeling import load_adapter_weights, load_student, release_gpu_cache
from gram_sdpo.modeling.rollout import sample_responses
from gram_sdpo.modeling.vllm_engine import make_sampler
from gram_sdpo.objectives.sdpo import (
    choose_solution,
    example_losses,
    fits_context,
    teacher_prompt_ids,
    teacher_solution,
)
from gram_sdpo.scoring.scoring import epistemic_token_count, is_correct
from gram_sdpo.utils.logging_utils import configure_logging, get_logger

logger = get_logger(__name__)

ScoreFn = Callable[[str, str, bool], bool]


def _mean(values: list[float]) -> float:
    """Average a list, returning 0.0 for an empty one."""
    return sum(values) / len(values) if values else 0.0


def train_step(
    model: Any,
    tokenizer: Any,
    optimizer: torch.optim.Optimizer,
    config: Config,
    questions: list[Problem],
    score_fn: ScoreFn,
    rng: random.Random,
    generator: torch.Generator,
    sampler: Any | None = None,
) -> dict[str, float]:
    """Run one SDPO step: sample, score, and update on the usable attempts.

    Args:
        model: The student.
        tokenizer: Its tokenizer.
        optimizer: Optimizer over the adapter weights.
        config: The run configuration.
        questions: The questions for this step.
        score_fn: ``(response, reference answer, finished) -> correct``.
        rng: Random source for solution choice.
        generator: Random generator for the Gram token sample.
        sampler: Optional ``VllmSampler``. The student's current adapter is
            saved and handed to it before sampling.

    Returns:
        Metrics for the step: accuracy, response length, uncertainty-word
        count, how many attempts were trained on, sampling speed, peak GPU
        memory, and the mean of each loss. For the solutions ``s``: how many
        attempts got their own attempt or a group member's
        (``solutions_from_self``, ``solutions_from_group``), the mean length
        of ``s`` as the self-teacher sees it (``mean_solution_tokens``), the
        longest self-teacher input (``max_teacher_input_tokens``, prompt plus
        response cut at ``loss.train_max_tokens``), and how many attempts
        were dropped because that input exceeds the model's context
        (``attempts_skipped_context``). These come from tokenization alone.
    """
    prompts = [
        render_prompt(tokenizer, student_messages(q.question), config.model.enable_thinking)
        for q in questions
    ]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    sampling_started = time.time()
    if sampler is not None:
        sampler.use_student(model, Path(config.train.output_dir) / "vllm_adapter")
    groups = sample_responses(
        model,
        tokenizer,
        prompts,
        n_per_prompt=config.rollout.rollouts_per_question,
        max_new_tokens=config.rollout.max_new_tokens,
        temperature=config.rollout.temperature,
        top_p=config.rollout.top_p,
        top_k=config.rollout.top_k,
        batch_size=config.rollout.batch_size,
        sampler=sampler,
    )
    sampling_seconds = time.time() - sampling_started
    release_gpu_cache()

    examples: list[tuple[Problem, list[int], str]] = []
    scores: list[float] = []
    lengths: list[float] = []
    markers: list[float] = []
    unfinished = 0
    questions_without_solution = 0
    sources = {"self": 0, "group": 0}
    solution_tokens: list[float] = []
    max_teacher_input = 0
    skipped_context = 0
    for problem, group in zip(questions, groups, strict=True):
        correct = [score_fn(rollout.text, problem.answer, rollout.finished) for rollout in group]
        scores.extend(float(ok) for ok in correct)
        lengths.extend(float(len(rollout.token_ids)) for rollout in group)
        markers.extend(float(epistemic_token_count(rollout.text)) for rollout in group)
        unfinished += sum(not rollout.finished for rollout in group)
        if not any(correct):
            questions_without_solution += 1
            continue
        for index, rollout in enumerate(group):
            chosen = choose_solution(group, correct, index, rng, config.loss.solution_excludes_self)
            if chosen is None:
                continue
            solution, source = chosen
            examples.append((problem, rollout.token_ids, solution))
            # Logging only: the same helpers example_losses uses, so the
            # numbers describe what the self-teacher actually reads.
            sources[source] += 1
            seen = teacher_solution(config, solution)
            solution_tokens.append(float(len(tokenizer(seen, add_special_tokens=False).input_ids)))
            teacher_prompt = teacher_prompt_ids(tokenizer, config, problem.question, solution)
            response = rollout.token_ids[: config.loss.train_max_tokens]
            max_teacher_input = max(max_teacher_input, len(teacher_prompt) + len(response))
            if not fits_context(model, teacher_prompt, response):
                skipped_context += 1

    model.train()
    optimizer.zero_grad(set_to_none=True)
    sums: dict[str, float] = {}
    used = 0
    for problem, response_ids, solution in examples:
        losses = example_losses(
            model, tokenizer, config, problem.question, response_ids, solution, generator
        )
        if losses is None:
            continue
        (losses["total"] / len(examples)).backward()
        used += 1
        for name, value in losses.items():
            sums[name] = sums.get(name, 0.0) + float(value.detach())
        del losses
        release_gpu_cache()
    if used:
        trainable = [p for p in model.parameters() if p.requires_grad]
        torch.nn.utils.clip_grad_norm_(trainable, config.train.grad_clip)
        optimizer.step()

    metrics = {
        "train_accuracy": _mean(scores),
        "mean_response_tokens": _mean(lengths),
        "mean_epistemic_tokens": _mean(markers),
        "unfinished_fraction": unfinished / max(1, len(scores)),
        "questions_without_solution": float(questions_without_solution),
        "attempts_trained": float(used),
        "solutions_from_self": float(sources["self"]),
        "solutions_from_group": float(sources["group"]),
        "mean_solution_tokens": _mean(solution_tokens),
        "max_teacher_input_tokens": float(max_teacher_input),
        "attempts_skipped_context": float(skipped_context),
        "sampling_seconds": round(sampling_seconds, 2),
        "sampled_tokens_per_second": sum(lengths) / max(sampling_seconds, 1e-9),
        "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9
        if torch.cuda.is_available()
        else 0.0,
    }
    metrics.update({f"loss_{name}": total / used for name, total in sums.items()} if used else {})
    return metrics


TRAINER_STATE_FILE = "trainer_state.pt"


def latest_checkpoint(run_dir: Path) -> Path | None:
    """Return the newest checkpoint folder that can be resumed from.

    Args:
        run_dir: The run folder.

    Returns:
        The highest-numbered ``step-*`` folder that holds a trainer state
        file, or ``None`` when there is none.
    """
    candidates = [
        folder
        for folder in sorted((run_dir / "checkpoints").glob("step-*"))
        if (folder / TRAINER_STATE_FILE).exists()
    ]
    return candidates[-1] if candidates else None


def save_checkpoint(
    checkpoint: Path,
    model: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    step: int,
    keep_all_trainer_states: bool = False,
) -> list[Path]:
    """Save the adapter and trainer state, then drop older trainer states.

    The optimizer state is about twice the adapter's size, so by default only
    the newest checkpoint keeps it. Older checkpoints keep their adapters,
    which is all evaluation needs. The new trainer state is written in full
    (to a temporary name, then renamed) before anything is deleted, so a crash
    during a save always leaves at least one checkpoint that can be resumed.

    On Google Drive, deleted files go to the Drive trash and still count
    toward the quota until the trash is emptied.

    Args:
        checkpoint: The new ``step-*`` folder.
        model: The PEFT student, whose adapter is saved.
        optimizer: The optimizer, saved for resuming.
        scheduler: The learning rate scheduler, saved for resuming.
        step: The step just finished.
        keep_all_trainer_states: Keep the trainer state in every checkpoint.

    Returns:
        The trainer state files that were deleted.
    """
    model.save_pretrained(str(checkpoint))
    partial = checkpoint / f"{TRAINER_STATE_FILE}.tmp"
    torch.save(
        {"step": step, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()},
        partial,
    )
    partial.replace(checkpoint / TRAINER_STATE_FILE)
    logger.info("Saved adapter and trainer state to %s", checkpoint)
    if keep_all_trainer_states:
        return []
    removed = []
    for folder in sorted(checkpoint.parent.glob("step-*")):
        state_file = folder / TRAINER_STATE_FILE
        if folder.name < checkpoint.name and state_file.exists():
            state_file.unlink()
            removed.append(state_file)
    logger.info(
        "Removed older trainer states: %s",
        ", ".join(str(path) for path in removed) if removed else "none",
    )
    return removed


DEFAULT_ROLLOUT_CAP = 4096


def check_resume_rollout_cap(run_dir: Path, config: Config) -> None:
    """Refuse to resume a run with a different rollout cap than it started with.

    The cap changes which attempts are cut off, and so which groups have a
    correct rollout. A run that switched caps partway through would mix two
    training regimes under one folder name, which does not include the cap.

    Args:
        run_dir: The run folder, before ``config.yaml`` is rewritten.
        config: The configuration of the run being resumed.

    Raises:
        ValueError: The saved ``rollout.max_new_tokens`` (4096 when the key is
            missing) differs from ``config.rollout.max_new_tokens``.
    """
    saved_file = run_dir / "config.yaml"
    if not saved_file.exists():
        return
    saved = yaml.safe_load(saved_file.read_text(encoding="utf-8")) or {}
    saved_cap = (saved.get("rollout") or {}).get("max_new_tokens", DEFAULT_ROLLOUT_CAP)
    current_cap = config.rollout.max_new_tokens
    if saved_cap != current_cap:
        raise ValueError(
            f"{run_dir} was trained with rollout.max_new_tokens={saved_cap}, but this run "
            f"asks for {current_cap}. Use a new run folder (train.output_dir), or pass "
            "--force to resume with the new cap anyway."
        )


def train(
    config: Config,
    score_fn: ScoreFn = is_correct,
    model: Any | None = None,
    tokenizer: Any | None = None,
    problems: list[Problem] | None = None,
    resume: bool = False,
    sampler: Any | None = None,
    force: bool = False,
) -> Path:
    """Train the student with SDPO and save adapter checkpoints.

    Args:
        config: The run configuration.
        score_fn: Answer checker. Tests pass a stand-in.
        model: Optional preloaded student, for tests.
        tokenizer: Optional preloaded tokenizer, for tests.
        problems: Optional preloaded training problems, for tests.
        resume: Continue from the newest checkpoint in the run folder when
            there is one. The adapter, optimizer, and schedule are restored.
            Random draws restart from a seed derived from the step, so a
            resumed run is repeatable but not identical to an unbroken one.
        sampler: Optional preloaded ``VllmSampler``, for tests. When it is
            ``None`` and ``inference.engine`` is ``vllm``, one is started.
        force: Resume even when the run folder's saved
            ``rollout.max_new_tokens`` differs from this config's.

    Raises:
        ValueError: ``resume`` is set, the run folder has a resumable
            checkpoint, and its saved rollout cap differs (see
            ``check_resume_rollout_cap``), unless ``force`` is set.

    Returns:
        The run folder. It holds ``config.yaml``, ``train_log.jsonl``, and a
        ``checkpoints`` folder with one adapter per saved step. Only the
        newest checkpoint keeps ``trainer_state.pt`` unless
        ``train.keep_all_trainer_states`` is set (see ``save_checkpoint``).
    """
    run_dir = Path(config.train.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    # Checked before config.yaml is overwritten with the new settings.
    if resume and not force and latest_checkpoint(run_dir) is not None:
        check_resume_rollout_cap(run_dir, config)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config.to_dict()), encoding="utf-8")

    torch.manual_seed(config.train.seed)
    rng = random.Random(config.train.seed)
    generator = torch.Generator().manual_seed(config.train.seed)

    # vLLM starts first, while the GPU is still empty, so it can claim its share.
    if sampler is None:
        sampler = make_sampler(config)
    if model is None or tokenizer is None:
        model, tokenizer, _ = load_student(config.model)
    if problems is None:
        all_problems = load_problems(config.data.train_dataset)
        problems, _ = split_train_heldout(
            all_problems,
            config.data.heldout_size,
            config.data.seed,
            config.data.max_train_questions,
        )
    logger.info("Training on %d questions for %d steps", len(problems), config.train.steps)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=config.train.learning_rate, weight_decay=config.train.weight_decay
    )
    warmup = max(1, config.train.warmup_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / warmup))

    first_step = 1
    checkpoint = latest_checkpoint(run_dir) if resume else None
    if checkpoint is not None:
        load_adapter_weights(model, checkpoint)
        state = torch.load(checkpoint / TRAINER_STATE_FILE, weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        first_step = int(state["step"]) + 1
        rng = random.Random(config.train.seed + first_step)
        generator = torch.Generator().manual_seed(config.train.seed + first_step)
        torch.manual_seed(config.train.seed + first_step)
        logger.info("Resuming from %s at step %d", checkpoint, first_step)

    log_path = run_dir / "train_log.jsonl"
    with log_path.open("a", encoding="utf-8") as log_file:
        for step in range(first_step, config.train.steps + 1):
            started = time.time()
            batch = rng.sample(problems, min(config.train.questions_per_step, len(problems)))
            metrics = train_step(
                model, tokenizer, optimizer, config, batch, score_fn, rng, generator, sampler
            )
            if metrics["attempts_trained"]:
                scheduler.step()
            metrics.update(
                step=step, lr=scheduler.get_last_lr()[0], seconds=round(time.time() - started, 2)
            )
            log_file.write(json.dumps(metrics) + "\n")
            log_file.flush()
            logger.info(
                "step %d | acc %.3f | tokens %.0f | trained %d | loss %.4f",
                step,
                metrics["train_accuracy"],
                metrics["mean_response_tokens"],
                int(metrics["attempts_trained"]),
                metrics.get("loss_total", float("nan")),
            )
            if step % config.train.save_every == 0 or step == config.train.steps:
                save_checkpoint(
                    run_dir / "checkpoints" / f"step-{step:05d}",
                    model,
                    optimizer,
                    scheduler,
                    step,
                    config.train.keep_all_trainer_states,
                )
    return run_dir


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point for training."""
    parser = argparse.ArgumentParser(description="Train a student with SDPO.")
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    parser.add_argument(
        "--override",
        nargs="+",
        action="extend",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="Change settings. Takes one or more values and may be repeated.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from the newest checkpoint in the run folder, if any.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="With --resume, continue even if the run folder used a different rollout cap.",
    )
    args = parser.parse_args(argv)
    config = load_config(args.config, args.override)
    configure_logging(log_file=Path(config.train.output_dir) / "train.log")
    train(config, resume=args.resume, force=args.force)


if __name__ == "__main__":
    main()
