<!-- GenAI disclosure: Claude (Anthropic) generated this file as part of the
     initial repo skeleton. On December 12, 2026, Claude wrote the Aim and Status
     sections and the architecture diagram at Rajiv Khandpur's request, from the
     proposal and the files in results/. Rajiv Khandpur reviewed the changes. -->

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

Self-Distillation Policy Optimization (SDPO; Hübotter et al., 2026) trains a
model on a token-level signal it produces for itself: the same model, shown a
correct solution, acts as its own teacher. On math, Kim et al. (2026) found that
SDPO can shorten responses, cut uncertainty words such as "wait" and "hmm", and
lower accuracy on out-of-distribution problems.

DINOv3 (Siméoni et al., 2025) uses Gram anchoring to keep image patch features
consistent during long training. We apply the same idea to an LLM's token
representations. During SDPO, a Gram loss keeps the pairwise similarities between
the student's hidden states close to those of the base model. The research
question is whether this reduces the out-of-distribution drop while keeping most
of SDPO's in-domain gain.

We compare four settings, training LoRA adapters on Qwen3-1.7B:

- the untrained base model
- SDPO alone
- SDPO plus a KL penalty toward the base model's outputs (the baseline regularizer)
- SDPO plus Gram anchoring, at several weights

Data and evaluation:

- **Training:** DAPO-Math-17k (Yu et al., 2025). Evaluation uses 100 of its
  held-out problems as the in-domain test.
- **Out-of-distribution tests:** AIME24 (30 problems) and AMC23 (40 problems),
  the benchmarks on which Kim et al. measured the drop.
- **Metrics:** Acc@16 (accuracy averaged over 16 samples per problem), response
  length, uncertainty words per response, Gram distance from the base model, and
  per-layer drift (Gram distance and CKA at every hidden state).

## Status

The code is complete and tested: `pytest` runs 151 tests on CPU with small
models. Experiments 1 and 2 of the proposal have run on rented GPUs.

The proposal runs Experiments 3 and 4 with the best Gram weight from
Experiment 2. Experiment 2 did not produce one: no Gram weight gave a clear,
repeatable accuracy gain over plain SDPO (see the results below). We
therefore did not run Experiment 3 (anchoring to the self-teacher instead of the
base model). The code supports it with `loss.gram_target=teacher`.

In place of Experiment 4's training runs, which would anchor different layers
and compare accuracy, we measured drift at every layer. The thinking-on
runs record Gram distance and CKA against the base model at every hidden state,
every 5 training steps (`results/thinking_on_rerun/drift_by_layer.csv`). At step
100:

- In plain SDPO, drift is largest at the final hidden state (Gram distance
  0.0017), about five times the largest value at any earlier layer.
- Anchoring only the final hidden state (Gram weight 100) also kept every earlier
  layer close to the base model: Gram distance stayed below 0.00004 at all of
  them.

This suggests that anchoring a middle layer as well would add little constraint.
We did not test that with training runs. The code supports them with
`loss.gram_layers` (for example `bash scripts/run_plan.sh sdpo_gram 1.0 14`).

| Results | Folder | What ran |
| --- | --- | --- |
| Thinking off | `results/` | 10 training runs: SDPO, the KL penalty and Gram anchoring (weights 1.0 and 0.1), seeds 0 and 1 with the KL form of the SDPO loss, and seed 0 with the JS form. Three tests of the base model. 4,096-token limit. |
| Thinking on | `results/thinking_on_rerun/` | SDPO, the KL penalty (0.1), and Gram anchoring (weight 100). Seed 0, JS form of the SDPO loss, 16,384-token training and 32,768-token evaluation limits. Drift measured every 5 training steps. Scored with the rule from PR #16. |

Headline results, Acc@16 after 100 training steps:

| Run | In-domain | AIME24 | AMC23 | Gram distance |
| --- | --- | --- | --- | --- |
| **Thinking on** (seed 0, JS) | | | | |
| Base model | 67.1% | 46.0% | 83.0% | 0 |
| SDPO | 40.7% | 15.6% | 58.3% | 0.0017 |
| SDPO + KL penalty (0.1) | 54.5% | 26.3% | 71.1% | 0.0014 |
| SDPO + Gram anchoring (100) | 43.4% | 21.0% | 56.7% | 0.00004 |
| **Thinking off** (mean of seeds, KL form) | | | | |
| Base model (3 tests) | 31.2% | 12.3% | 45.5% | 0 |
| SDPO (2 seeds) | 22.8% | 7.0% | 40.0% | 0.0046 |
| SDPO + KL penalty (0.1, 2 seeds) | 24.5% | 7.0% | 40.4% | 0.0040 |
| SDPO + Gram anchoring (1.0, 2 seeds) | 22.8% | 5.3% | 40.6% | 0.0011 |

- SDPO lowered accuracy on all three test sets, including the in-domain one, with
  thinking on and off. Responses got shorter and used fewer uncertainty words.
- Gram anchoring cut Gram distance sharply in every setting. With thinking off,
  it did not bring accuracy back beyond the spread between seeds.
- With thinking on, Gram anchoring scored above SDPO on AIME24 and in-domain and
  below it on AMC23. The KL penalty kept the most accuracy of the trained runs on
  all three test sets. Each thinking-on setting has one seed.

The README in each results folder lists every run, the full metrics, and the
caveats.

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

![How the pieces of the gram_sdpo package connect](docs/architecture.png)

The editable source is `docs/architecture.drawio`. Open it at
[app.diagrams.net](https://app.diagrams.net).

## Data

No data is stored in this repository. The code downloads each dataset from
the Hugging Face Hub the first time it is needed:

| Name | Source | Use |
| --- | --- | --- |
| `dapo-math-17k` | `BytedTsinghua-SIA/DAPO-Math-17k` | Training, plus a held-out in-domain test split |
| `aime24` | `BytedTsinghua-SIA/AIME-2024` | Out-of-distribution test |
| `amc23` | `zwhe99/amc23` | Out-of-distribution test |

Kim et al. (2026) do not name the source of their AIME24 and AMC23 files, so
these Hub copies may differ from theirs.

## Development

```bash
ruff format .
ruff check .
pytest
```

Every function, method, and class gets a docstring. Ruff enforces this
through the `D` rules in `pyproject.toml`.
