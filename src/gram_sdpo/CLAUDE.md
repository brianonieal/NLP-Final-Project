# gram_sdpo

Self-distillation policy optimization (SDPO) for Qwen3-1.7B, regularized with a
Gram anchoring loss toward the base model's hidden states. The research question:
does Gram anchoring keep out-of-distribution reasoning (AIME24, AMC23) and
epistemic verbalization near the base model while keeping SDPO's in-domain gain?
The experiments mirror Kim et al. (2026), "Why Does Self-Distillation (Sometimes)
Degrade the Reasoning Capability of LLMs?", with Gram anchoring added.

## Layout

| Path | Role |
| --- | --- |
| `config.py` | Typed dataclass config loaded from `configs/*.yaml`, with `--override` support |
| `utils/logging_utils.py` | `get_logger`, `configure_logging` |
| `utils/samples.py` | The saved-sample file format and `sample_metrics` |
| `data/data.py` | Datasets, the train/held-out split, student and self-teacher prompts |
| `scoring/scoring.py` | Boxed-answer checking and the epistemic token count |
| `modeling/modeling.py` | Model + LoRA loading and the `base_model()` context |
| `modeling/rollout.py` | Batched sampling |
| `objectives/losses.py` | SDPO divergence, Gram loss, token sampling (plain tensors) |
| `objectives/sdpo.py` | The per-example loss and `gram_distance` |
| `training/train.py` | Training loop, checkpoint resume, and the `train` command |
| `evaluation/evaluate.py` | Benchmarks, probes, Gram distance, and the `evaluate` command |
| `analysis/report.py` | Results table and the `report` command |
| `analysis/timing.py` | Timing projections and the `timing` command |
| `analysis/budget_curve.py` | Acc@k at shorter response budgets, from saved samples |

Each subpackage's `__init__.py` holds only a docstring. Import from the module:
`from gram_sdpo.objectives.losses import gram_loss`.

## Commands

```bash
python -m gram_sdpo.training.train --config configs/sdpo.yaml [--resume] [--override k=v ...]
python -m gram_sdpo.evaluation.evaluate --config configs/sdpo.yaml --checkpoints base all
python -m gram_sdpo.analysis.report --runs runs
python -m gram_sdpo.analysis.timing --runs runs --plan configs/sdpo.yaml
python -m gram_sdpo.analysis.budget_curve --run runs/sdpo --checkpoint base
```

These module paths also appear in:
- `pyproject.toml` (`[project.scripts]`)
- `scripts/run_plan.sh`
- `notebooks/colab_run.ipynb`
- `README.md` and `results/README.md`

Update all of them when a module moves.

## Dependency direction

```
training, evaluation ── objectives ── modeling, data, scoring ── config, utils
analysis ── config, utils   (no torch)
```

One known exception: `evaluation/evaluate.py` imports `ScoreFn` and `_mean` from
`training/train.py`.

## Conventions

- Every file starts with a GenAI disclosure comment. Keep it, and say who reviewed it.
- Google-style docstrings on every module, class, function, and method. Ruff
  enforces this (`D` rules in `pyproject.toml`).
- Log with `get_logger(__name__)`. Only a `main()` calls `configure_logging()`.
- Heavy optional imports (`transformers`, `peft`, `pandas`, `huggingface_hub`,
  `math_verify`) are imported inside functions.
- `.gitignore` ignores only the top-level `/data/`, so `src/gram_sdpo/data/` is tracked.

## Checks

```bash
ruff format . && ruff check . && pytest
```

Tests run on CPU with a tiny GPT-2 and LoRA (`tests/conftest.py`) and the `toy` dataset.
