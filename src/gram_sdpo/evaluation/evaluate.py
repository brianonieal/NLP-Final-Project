# GenAI disclosure: Claude (Anthropic) generated this file. Brian Onieal reviewed it.
"""Evaluation: Acc@k, response length, uncertainty words, and Gram distance.

Run it with ``python -m gram_sdpo.evaluation.evaluate --config configs/<file>.yaml``.
Each checkpoint gets one JSON file under ``<run folder>/eval``, and every
sampled response is saved under ``<run folder>/eval/<checkpoint>/``, one
gzipped JSONL file per benchmark. A benchmark whose sample file is already
complete is not sampled again, so an interrupted evaluation resumes. With
``--drift-only`` the benchmarks are skipped and only the drift from the base
model is measured on the probes (``gram_distance`` and the per-layer
``drift`` scan); those files go to ``<run folder>/drift``.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

import torch

from gram_sdpo.config import Config, load_config
from gram_sdpo.data.data import (
    Problem,
    load_problems,
    render_prompt,
    split_train_heldout,
    student_messages,
)
from gram_sdpo.modeling.modeling import base_model, load_adapter_weights, load_student
from gram_sdpo.modeling.rollout import sample_responses
from gram_sdpo.modeling.vllm_engine import make_sampler
from gram_sdpo.objectives.sdpo import gram_distance, layer_drift
from gram_sdpo.scoring.scoring import epistemic_token_count, is_correct
from gram_sdpo.training.train import ScoreFn, _mean
from gram_sdpo.utils.logging_utils import configure_logging, get_logger
from gram_sdpo.utils.samples import (
    LEGACY_MAX_NEW_TOKENS,
    is_complete,
    read_samples,
    sample_metrics,
    samples_file,
    write_samples,
)

logger = get_logger(__name__)


class BudgetMismatchError(RuntimeError):
    """An existing result file was made with a different response budget."""


def eval_settings(config: Config) -> dict[str, Any]:
    """Return the sampling settings that every result file records.

    Args:
        config: The run configuration.

    Returns:
        ``max_new_tokens``, ``samples_per_problem``, ``temperature``,
        ``top_p``, and ``top_k`` from ``config.eval``.
    """
    return {
        "max_new_tokens": config.eval.max_new_tokens,
        "samples_per_problem": config.eval.samples_per_problem,
        "temperature": config.eval.temperature,
        "top_p": config.eval.top_p,
        "top_k": config.eval.top_k,
    }


def check_budget(result_file: Path, config: Config) -> None:
    """Refuse to skip a result file that was made with another response budget.

    Args:
        result_file: An existing ``<run>/eval/<checkpoint>.json``.
        config: The run configuration.

    Raises:
        BudgetMismatchError: When the file's ``max_new_tokens`` (4096 when the
            file does not record one) differs from ``eval.max_new_tokens``.
    """
    saved = json.loads(result_file.read_text(encoding="utf-8"))
    budget = saved.get("max_new_tokens", LEGACY_MAX_NEW_TOKENS)
    if budget != config.eval.max_new_tokens:
        raise BudgetMismatchError(
            f"{result_file} was evaluated with max_new_tokens={budget}, but this run asks for "
            f"eval.max_new_tokens={config.eval.max_new_tokens}. Its numbers are not comparable. "
            "Pass --force to evaluate it again, or move the file away."
        )


def heldout_problems(config: Config) -> list[Problem]:
    """Return the in-domain test split, which also supplies the probes.

    Args:
        config: The run configuration.

    Returns:
        The held-out problems from ``split_train_heldout``.
    """
    all_train = load_problems(config.data.train_dataset)
    _, heldout = split_train_heldout(all_train, config.data.heldout_size, config.data.seed)
    return heldout


def benchmark_problems(config: Config) -> tuple[dict[str, list[Problem]], list[Problem]]:
    """Load the problems for every benchmark in the config.

    Args:
        config: The run configuration.

    Returns:
        ``(benchmarks, heldout)``. ``benchmarks`` maps each name to its
        problems, cut to ``eval.max_problems`` when that is set. ``heldout``
        is the full in-domain test split, which also supplies the probes.
    """
    heldout = heldout_problems(config)
    benchmarks: dict[str, list[Problem]] = {}
    for name in config.eval.benchmarks:
        problems = heldout if name == "heldout" else load_problems(name)
        benchmarks[name] = problems[: config.eval.max_problems]
    return benchmarks, heldout


def sample_benchmark(
    model: Any,
    tokenizer: Any,
    config: Config,
    problems: list[Problem],
    score_fn: ScoreFn,
    sampler: Any | None = None,
) -> list[dict[str, Any]]:
    """Sample k responses per problem and score each one.

    Args:
        model: The model to evaluate.
        tokenizer: Its tokenizer.
        config: The run configuration.
        problems: The benchmark's problems.
        score_fn: ``(response, reference answer, finished) -> correct``.
        sampler: Optional ``VllmSampler``, already pointed at the checkpoint.

    Returns:
        One record per sample in the format of ``utils/samples.py``.
    """
    prompts = [
        render_prompt(tokenizer, student_messages(p.question), config.model.enable_thinking)
        for p in problems
    ]
    groups = sample_responses(
        model,
        tokenizer,
        prompts,
        n_per_prompt=config.eval.samples_per_problem,
        max_new_tokens=config.eval.max_new_tokens,
        temperature=config.eval.temperature,
        top_p=config.eval.top_p,
        top_k=config.eval.top_k,
        batch_size=config.eval.batch_size,
        sampler=sampler,
    )
    return [
        {
            "problem": problem_index,
            "sample": sample_index,
            "tokens": len(rollout.token_ids),
            "finished": rollout.finished,
            "correct": bool(score_fn(rollout.text, problem.answer, rollout.finished)),
            "epistemic": epistemic_token_count(rollout.text),
            "max_new_tokens": config.eval.max_new_tokens,
            "text": rollout.text,
        }
        for problem_index, (problem, group) in enumerate(zip(problems, groups, strict=True))
        for sample_index, rollout in enumerate(group)
    ]


def evaluate_benchmark(
    model: Any,
    tokenizer: Any,
    config: Config,
    problems: list[Problem],
    score_fn: ScoreFn,
    sampler: Any | None = None,
    sample_path: Path | None = None,
    resume: bool = True,
) -> dict[str, float]:
    """Score the model on one benchmark, reusing saved samples when they match.

    Args:
        model: The model to evaluate.
        tokenizer: Its tokenizer.
        config: The run configuration.
        problems: The benchmark's problems.
        score_fn: ``(response, reference answer, finished) -> correct``.
        sampler: Optional ``VllmSampler``, already pointed at the checkpoint.
        sample_path: Where to save the samples. ``None`` saves nothing.
        resume: Reuse a complete sample file at ``sample_path`` when it has
            the same problems, k, and budget, instead of sampling again.

    Returns:
        ``acc_at_k`` (accuracy averaged over the k samples of each problem,
        then over problems), ``pass_at_k`` (share of problems with at least
        one correct sample), mean response length in tokens, mean
        uncertainty-word count, and the share of responses cut off by the
        token limit.
    """
    k = config.eval.samples_per_problem
    if resume and sample_path is not None and sample_path.exists():
        records = read_samples(sample_path)
        if is_complete(records, len(problems), k, config.eval.max_new_tokens):
            logger.info("Reusing %d saved samples from %s", len(records), sample_path)
            return sample_metrics(records)
        logger.warning("%s is for other settings. Sampling again.", sample_path)
    records = sample_benchmark(model, tokenizer, config, problems, score_fn, sampler)
    if sample_path is not None:
        write_samples(sample_path, records)
        logger.info("Saved %d samples to %s", len(records), sample_path)
    return sample_metrics(records)


def load_or_build_probes(
    model: Any,
    tokenizer: Any,
    config: Config,
    heldout: list[Problem],
    sampler: Any | None = None,
) -> list[dict[str, Any]]:
    """Return the fixed responses used to measure Gram distance.

    The probes are base-model responses to held-out questions. They are
    sampled once and saved, so every checkpoint of every run is measured on
    the same text. The file records the model and the thinking mode. A saved
    file that does not match both is rebuilt, so thinking-on runs are never
    measured on thinking-off text. Files saved before the thinking mode was
    recorded were all sampled with thinking off.

    Args:
        model: A PEFT model. Probes are sampled with its adapters off.
        tokenizer: Its tokenizer.
        config: The run configuration.
        heldout: The in-domain test problems.
        sampler: Optional ``VllmSampler``. It samples from the base model.

    Returns:
        A list of ``{"question": str, "response_ids": list[int]}``.
    """
    path = Path(config.eval.probe_file)
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        thinking = saved.get("enable_thinking", False)
        if saved.get("model") == config.model.name and thinking == config.model.enable_thinking:
            logger.info("Using %d saved probes from %s", len(saved["probes"]), path)
            return saved["probes"]
        logger.warning("Probe file %s is for another model or thinking mode. Rebuilding it.", path)
    questions = heldout[: config.eval.probe_size]
    prompts = [
        render_prompt(tokenizer, student_messages(p.question), config.model.enable_thinking)
        for p in questions
    ]
    torch.manual_seed(config.data.seed)
    if sampler is not None:
        sampler.use_adapter(None)
    with base_model(model):
        groups = sample_responses(
            model,
            tokenizer,
            prompts,
            n_per_prompt=1,
            max_new_tokens=min(config.eval.max_new_tokens, config.loss.train_max_tokens),
            temperature=config.eval.temperature,
            top_p=config.eval.top_p,
            top_k=config.eval.top_k,
            batch_size=config.eval.batch_size,
            sampler=sampler,
        )
    probes = [
        {"question": p.question, "response_ids": group[0].token_ids}
        for p, group in zip(questions, groups, strict=True)
        if len(group[0].token_ids) >= 2
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = {
        "model": config.model.name,
        "enable_thinking": config.model.enable_thinking,
        "probes": probes,
    }
    path.write_text(json.dumps(saved), encoding="utf-8")
    logger.info("Saved %d probes to %s", len(probes), path)
    return probes


def _mean_std(values: list[float]) -> tuple[float | None, float | None]:
    """Mean and population standard deviation of the finite values, or ``None``s."""
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return None, None
    return statistics.fmean(finite), statistics.pstdev(finite)


def summarize_drift(
    per_probe: list[dict[int, tuple[float, float]]],
) -> dict[str, dict[str, float | None]]:
    """Average ``layer_drift`` results over probes, layer by layer.

    Tokens are never pooled across probes: each probe gives one value per
    layer, and those values are averaged.

    Args:
        per_probe: One ``layer_drift`` result per probe.

    Returns:
        ``{str(state): {"gram", "gram_std", "cka", "cka_std"}}``: the mean
        and population standard deviation (``statistics.pstdev``) over
        probes. Non-finite values (CKA on a probe shorter than 4 tokens) are
        left out, and a layer with none left gets ``None``.
    """
    if not per_probe:
        return {}
    summary = {}
    for state in sorted(per_probe[0]):
        gram, gram_std = _mean_std([drift[state][0] for drift in per_probe])
        cka, cka_std = _mean_std([drift[state][1] for drift in per_probe])
        summary[str(state)] = {"gram": gram, "gram_std": gram_std, "cka": cka, "cka_std": cka_std}
    return summary


def evaluate_checkpoint(
    model: Any,
    tokenizer: Any,
    config: Config,
    benchmarks: dict[str, list[Problem]],
    probes: list[dict[str, Any]],
    score_fn: ScoreFn = is_correct,
    sampler: Any | None = None,
    samples_dir: Path | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Evaluate the model as it stands on every benchmark and on the probes.

    Args:
        model: The model, with the checkpoint's adapter weights loaded.
        tokenizer: Its tokenizer.
        config: The run configuration.
        benchmarks: Problems for each benchmark name.
        probes: Fixed responses for the Gram-distance measure.
        score_fn: Answer checker. Tests pass a stand-in.
        sampler: Optional ``VllmSampler``, already pointed at the checkpoint.
        samples_dir: Folder for one sample file per benchmark, usually
            ``<run>/eval/<checkpoint>``. ``None`` saves no samples.
        resume: Reuse complete, matching sample files in ``samples_dir``.

    Returns:
        ``{"benchmarks": {name: metrics}, "gram_distance": float, "drift":
        {str(state): {"gram", "gram_std", "cka", "cka_std"}}}`` plus the
        sampling settings from ``eval_settings``. ``gram_distance`` is the
        mean over probes of ``gram_distance`` (averaged over
        ``loss.gram_layers``). ``drift`` covers every hidden state, with the
        mean and population standard deviation over probes (see
        ``summarize_drift``).
    """
    torch.manual_seed(config.train.seed)
    results: dict[str, Any] = {"benchmarks": {}, **eval_settings(config)}
    for name, problems in benchmarks.items():
        sample_path = None if samples_dir is None else samples_file(samples_dir, name)
        results["benchmarks"][name] = evaluate_benchmark(
            model, tokenizer, config, problems, score_fn, sampler, sample_path, resume
        )
        logger.info("%s: Acc@k %.3f", name, results["benchmarks"][name]["acc_at_k"])
    distances = [
        gram_distance(model, tokenizer, config, probe["question"], probe["response_ids"])
        for probe in probes
    ]
    results["gram_distance"] = _mean(distances)
    logger.info("Gram distance from the base model: %.6f", results["gram_distance"])
    drift = [
        layer_drift(model, tokenizer, config, probe["question"], probe["response_ids"])
        for probe in probes
    ]
    results["drift"] = summarize_drift(drift)
    if results["drift"]:
        last = len(results["drift"]) - 1
        values = [results["drift"][str(state)]["cka"] for state in (0, last // 2, last)]
        text = ["n/a" if value is None else f"{value:.4f}" for value in values]
        logger.info(
            "CKA with the base model at states 0, %d, %d: %s", last // 2, last, ", ".join(text)
        )
    return results


def checkpoint_folders(run_dir: Path, names: list[str]) -> list[Path | None]:
    """Resolve checkpoint names to folders.

    Args:
        run_dir: The run folder.
        names: ``"base"`` (no adapter), ``"all"`` (every saved step),
            ``"final"`` (the last saved step), or folder names such as
            ``"step-00020"``.

    Returns:
        Folders in the order requested. ``None`` stands for the base model.
    """
    saved = sorted((run_dir / "checkpoints").glob("step-*"))
    resolved: list[Path | None] = []
    for name in names:
        if name == "base":
            resolved.append(None)
        elif name == "all":
            resolved.extend(saved)
        elif name == "final":
            if not saved:
                raise FileNotFoundError(f"No checkpoints under {run_dir / 'checkpoints'}")
            resolved.append(saved[-1])
        else:
            folder = run_dir / "checkpoints" / name
            if not folder.is_dir():
                raise FileNotFoundError(f"No checkpoint at {folder}")
            resolved.append(folder)
    return resolved


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point for evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate checkpoints of a run.")
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=["all"],
        help="'base', 'all', 'final', or step folder names. 'base' must come first.",
    )
    parser.add_argument(
        "--override",
        nargs="+",
        action="extend",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="Change settings. Takes one or more values and may be repeated.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Evaluate again, and sample every benchmark again, even when a checkpoint "
        "already has a result file or saved samples.",
    )
    parser.add_argument(
        "--drift-only",
        action="store_true",
        help="Skip the benchmarks and only measure drift from the base model on the "
        "probes. Results go to <run>/drift instead of <run>/eval.",
    )
    args = parser.parse_args(argv)
    config = load_config(args.config, args.override)
    run_dir = Path(config.train.output_dir)
    configure_logging(log_file=run_dir / "eval.log")

    folders = checkpoint_folders(run_dir, args.checkpoints)
    if None in folders[1:]:
        raise ValueError("'base' must be the first checkpoint, before any adapter is loaded.")
    # vLLM starts first, while the GPU is still empty, so it can claim its share.
    # --drift-only never samples, so it never starts vLLM.
    sampler = None if args.drift_only else make_sampler(config)
    model, tokenizer, _ = load_student(config.model)
    if args.drift_only:
        # No benchmarks: evaluate_checkpoint then only measures drift on the probes.
        benchmarks, heldout = {}, heldout_problems(config)
    else:
        benchmarks, heldout = benchmark_problems(config)
    probes = load_or_build_probes(model, tokenizer, config, heldout, sampler)

    out_dir = run_dir / ("drift" if args.drift_only else "eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    for folder in folders:
        name = "base" if folder is None else folder.name
        out_file = out_dir / f"{name}.json"
        if out_file.exists() and not args.force:
            if not args.drift_only:  # drift samples nothing, so the budget does not apply
                check_budget(out_file, config)
            logger.info("Skipping %s: %s already exists", name, out_file)
            continue
        if folder is not None:
            load_adapter_weights(model, folder)
        if sampler is not None:
            sampler.use_adapter(folder)
        logger.info("%s %s", "Measuring drift for" if args.drift_only else "Evaluating", name)
        results = evaluate_checkpoint(
            model,
            tokenizer,
            config,
            benchmarks,
            probes,
            sampler=sampler,
            samples_dir=out_dir / name,
            resume=not args.force,
        )
        results.update(
            run=run_dir.name,
            checkpoint=name,
            step=0 if folder is None else int(name.split("-")[-1]),
            model=config.model.name,
            gram_weight=config.loss.gram_weight,
            kl_weight=config.loss.kl_weight,
            seed=config.train.seed,
            enable_thinking=config.model.enable_thinking,
            engine=config.inference.engine,
        )
        out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
        logger.info("Wrote %s", out_file)


if __name__ == "__main__":
    main()
