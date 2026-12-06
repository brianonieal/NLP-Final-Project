<!-- GenAI disclosure: Claude (Anthropic) generated this file as part of the
     initial repo skeleton. Sections marked TODO are not written yet. -->

# NLP Final Project: Gram Loss for Self-Distillation

EN.705.641.81 Natural Language Processing: Self-Supervised Models
Johns Hopkins University Engineering for Professionals, Fall 2026

## Team

- Brian W. Onieal
- Morgan Zinn
- Rajiv Khandpur

## Aim

This package tests whether adding a Gram loss regularizer to self-distillation
reduces the drop in out-of-distribution reasoning that self-distillation can
cause in a reasoning LLM. Experiments use Qwen3-1.7B.

TODO (team): expand with the research question, the papers this builds on,
the datasets, and the evaluation.

## Status

The experiment code is written and tested on CPU with small models. It has
not been run on a GPU with Qwen3-1.7B yet, and there are no results yet.

## Setup

```bash
conda env create -f environment.yml
conda activate nlp-final-project
pytest
```

## Usage

Each experiment is one YAML file in `configs/`. A run has three steps.

```bash
# 1. Train. Writes runs/<name>/ with a log and adapter checkpoints.
python -m gram_sdpo.training.train --config configs/sdpo.yaml

# 2. Evaluate. "base" scores the untrained model, "all" scores every checkpoint.
python -m gram_sdpo.evaluation.evaluate --config configs/sdpo.yaml --checkpoints base all
python -m gram_sdpo.evaluation.evaluate --config configs/sdpo.yaml --checkpoints all --drift-only  # drift only, no benchmarks

# 3. Collect every run into runs/results.csv and runs/results.md, and the per-layer
#    drift scan (eval/ and drift/ files) into runs/drift_by_layer.csv.
python -m gram_sdpo.analysis.report --runs runs
```

The configs map to the proposal's experiments:

| Config | What it runs |
| --- | --- |
| `configs/smoke.yaml` | A few-minute CPU check of the whole pipeline. Numbers mean nothing. |
| `configs/sdpo.yaml` | SDPO with no regularizer (Experiment 1, and the SDPO row of Experiment 2) |
| `configs/sdpo_kl.yaml` | SDPO plus the KL penalty baseline (Experiment 2) |
| `configs/sdpo_gram.yaml` | SDPO plus Gram anchoring (Experiment 2) |

Change any setting from the command line with `--override`:

```bash
# Sweep the Gram weight.
python -m gram_sdpo.training.train --config configs/sdpo_gram.yaml \
    --override loss.gram_weight=0.1 train.output_dir=runs/sdpo_gram_w0.1

# Experiment 3: anchor to the self-teacher instead of the base model.
python -m gram_sdpo.training.train --config configs/sdpo_gram.yaml \
    --override loss.gram_target=teacher train.output_dir=runs/sdpo_gram_teacher

# Experiment 4: anchor a middle layer and the final layer.
python -m gram_sdpo.training.train --config configs/sdpo_gram.yaml \
    --override "loss.gram_layers=[14, -1]" train.output_dir=runs/sdpo_gram_layers
```

Hidden state `-1` is the output of the model's final norm; every other hidden
state is the raw residual stream entering a decoder layer. By default
(`loss.gram_norm: input_norm`) the Gram loss and drift measures pass those raw
states through the receiving layer's `input_layernorm`, so every layer is
compared on normalized features. `loss.gram_norm=none` uses the raw states.

The same pieces are available from Python:

```python
from gram_sdpo import load_config
from gram_sdpo.training.train import train

config = load_config("configs/smoke.yaml", ["train.steps=1"])
run_folder = train(config)
```

### Running on Google Colab

`notebooks/colab_run.ipynb` installs the code on a Colab GPU, saves runs to
Google Drive, runs a short timing test, and then runs the experiments. A run
cut off by a dropped session continues with `--resume`, and evaluation skips
checkpoints that already have a result file.

### Running on a rented GPU

`scripts/run_plan.sh` runs one piece of the plan at a time on any single-GPU
Linux machine: `prepare`, `timing`, `base`, `sdpo`, `sdpo_kl`,
`sdpo_gram <weight>`, and `report`. Every piece can be rerun after an
interruption.

Set `SEED` to repeat a run with a different seed. Any seed other than 0 adds
`_s<SEED>` to the run folder name, so earlier runs are kept:

```bash
SEED=1 bash scripts/run_plan.sh sdpo      # writes runs/sdpo_s1
```

New runs reuse the probes saved in `results/probes.json`, so their Gram
distance is comparable with the runs in `results/`.

### Thinking-on reruns with vLLM

The first round of results in `results/` ran with thinking off and Hugging
Face sampling. The proposal runs every experiment with thinking on, and
thinking-on responses are several times longer, so the reruns sample with
vLLM. vLLM runs in the same job as training, on the same GPU. It gets the
student's current LoRA adapter before every sampling call, and it frees its
GPU memory while the training passes run.

```bash
pip install -e ".[vllm]"                      # on the GPU machine

export RUNS=runs THINKING=true ENGINE=vllm DIVERGENCE=jsd VLLM_MEM=0.8
bash scripts/run_plan.sh prepare
bash scripts/run_plan.sh timing                # one step each way; projects total run time
bash scripts/run_plan.sh base                  # run first and alone: also writes runs/probes_think.json
python -m gram_sdpo.analysis.budget_curve --run runs/sdpo_think_jsd --checkpoint base
CUDA_VISIBLE_DEVICES=0 bash scripts/run_plan.sh sdpo   # then one piece per GPU, in parallel
CUDA_VISIBLE_DEVICES=3 bash scripts/run_plan.sh inspect # once base has written the probes
```

`THINKING=true` adds `_think` to run folder names and measures Gram distance
on new thinking-on probes (`runs/probes_think.json`). The saved
`results/probes.json` was sampled with thinking off and is used only for
thinking-off runs. `ROLLOUT_TOKENS` is the training rollout limit (16384 with
thinking on) and goes to training only; `train --resume` refuses a run folder
saved with another cap unless `--force`. `TRAIN_TOKENS` sets the response
tokens the loss sees, and `VLLM_MEM` sets vLLM's share of GPU memory while
training.
Evaluation gets its own settings: `EVAL_TOKENS` (32768 with thinking on),
`EVAL_VLLM_MEM` (0.85), and `EVAL_K`. Evaluation saves every sample to
`<run>/eval/<checkpoint>/<benchmark>.jsonl.gz`, resumes per benchmark, and
stops if an existing result was made with another `max_new_tokens`.
`budget_curve` reads those samples and shows Acc@k as it would have been at
shorter limits.

`scripts/inspect_layers.py` checks what `loss.gram_norm` does before a middle
layer is anchored. On a few saved probes it compares raw and `input_norm`
hidden states of the base model at a few layers: the largest activations and
their channels, the mean and spread of the Gram matrix's off-diagonal values,
and how many tokens are nearly one-hot after L2 normalization. It needs only
Hugging Face and about 7 GB. `bash scripts/run_plan.sh inspect` runs it on the
probes of the current thinking mode (`INSPECT_PROBES=8`, layers 3, 7, 14, 21,
27 and 28) and saves the table to `${RUNS}/inspect_layers<suffix>.txt`; it
stops if `base` has not written the probe file yet.
`bash scripts/run_plan.sh sdpo_gram 1.0 14` then anchors hidden state 14 only,
in the run `sdpo_gram_w1.0_l14`.

## How the pieces connect

Paths are under `src/gram_sdpo/`. Each subpackage has a `CLAUDE.md`.

| Module | Job |
| --- | --- |
| `config.py` | Loads a YAML file into typed settings |
| `data/data.py` | Downloads the datasets and builds the student and self-teacher prompts |
| `modeling/modeling.py` | Loads the model, attaches LoRA adapters, and turns them off to get the base model |
| `modeling/rollout.py` | Samples responses in batches |
| `scoring/scoring.py` | Checks boxed answers and counts uncertainty words |
| `objectives/losses.py` | SDPO divergence, Gram loss, token sampling |
| `objectives/sdpo.py` | Combines the three forward passes into the loss for one example |
| `training/train.py` | The training loop |
| `evaluation/evaluate.py` | Acc@k, response length, uncertainty words, Gram distance, per-layer drift (Gram and CKA) |
| `analysis/report.py` | Collects results into one table |
| `analysis/timing.py` | Projects run time from a one-step timing run |
| `utils/logging_utils.py` | Logging setup shared by every module |

TODO (team): diagram showing how the pieces of the package connect
(draw.io or similar), saved to `docs/architecture.png` and embedded here.

## Data

No data is stored in this repository. The code downloads each dataset from
the Hugging Face Hub the first time it is needed:

| Name | Source | Use |
| --- | --- | --- |
| `dapo-math-17k` | `BytedTsinghua-SIA/DAPO-Math-17k` | Training, plus a held-out in-domain test split |
| `aime24` | `BytedTsinghua-SIA/AIME-2024` | Out-of-distribution test |
| `amc23` | `zwhe99/amc23` | Out-of-distribution test |

TODO (team): confirm these are the same AIME24 and AMC23 files Kim et al.
(2026) used. Their paper does not name the source.

## Development

```bash
ruff format .
ruff check .
pytest
```

Every function, method, and class gets a docstring. Ruff enforces this
through the `D` rules in `pyproject.toml`.
