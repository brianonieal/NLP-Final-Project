<!-- GenAI disclosure: Claude (Anthropic) generated this file from the run
     outputs in this folder. Brian Onieal reviewed it. -->

# Results: Qwen3-1.7B, thinking off, one seed

These are the outputs of the first full run of Experiments 1 and 2. Three
training runs and four evaluations ran on November 30 and December 1, 2026
(UTC), from commit `d462f6a` on `main`.

## What ran

| Run folder | What it is |
| --- | --- |
| `sdpo/` | SDPO with no regularizer. Also holds the base-model evaluation (`eval/base.json`). |
| `sdpo_kl/` | SDPO plus the KL penalty baseline, weight 0.1. |
| `sdpo_gram_w1.0/` | SDPO plus Gram anchoring to the base model, weight 1.0, final layer. |

Each run trained LoRA adapters (rank 16) for 100 steps, with 16 questions per
step, 4 attempts per question, a learning rate of 1e-4, and seed 0. Each
`config.yaml` records every setting the run used.

Each evaluation samples 16 answers per problem on 100 held-out DAPO-Math
problems, the 30 AIME24 problems, and the 40 AMC23 problems.

## Results

Acc@16 is the share of the 16 sampled answers per problem that are correct.
Gram distance is measured on the 32 saved probes in `probes.json`.

| Run | In-domain Acc@16 | AIME24 Acc@16 | AMC23 Acc@16 | Gram distance |
| --- | --- | --- | --- | --- |
| Base Qwen3-1.7B | 30.7% | 11.5% | 45.5% | 0.0000 |
| SDPO | 24.1% | 7.3% | 40.9% | 0.0045 |
| SDPO + KL penalty (weight 0.1) | 23.4% | 6.3% | 38.6% | 0.0041 |
| SDPO + Gram anchoring (weight 1.0) | 23.1% | 4.0% | 40.2% | 0.0012 |

Pass@16 is the share of problems with at least one correct answer in 16.

| Run | In-domain Pass@16 | AIME24 Pass@16 | AMC23 Pass@16 |
| --- | --- | --- | --- |
| Base Qwen3-1.7B | 69.0% | 30.0% | 85.0% |
| SDPO | 60.0% | 26.7% | 70.0% |
| SDPO + KL penalty (weight 0.1) | 60.0% | 20.0% | 70.0% |
| SDPO + Gram anchoring (weight 1.0) | 58.0% | 13.3% | 75.0% |

| Run | Mean response tokens (in-domain / AIME24 / AMC23) | Uncertainty words per response (in-domain / AIME24 / AMC23) |
| --- | --- | --- |
| Base Qwen3-1.7B | 2024 / 2598 / 1474 | 1.02 / 1.70 / 0.93 |
| SDPO | 1075 / 1303 / 863 | 0.25 / 0.34 / 0.16 |
| SDPO + KL penalty (weight 0.1) | 1049 / 1241 / 861 | 0.28 / 0.41 / 0.20 |
| SDPO + Gram anchoring (weight 1.0) | 1093 / 1323 / 918 | 0.25 / 0.29 / 0.21 |

`results.csv` and `results.md` hold the same numbers in one table.

## What the numbers show and do not show

- SDPO lowered accuracy on all three test sets, including the in-domain
  held-out problems. Responses got shorter and used fewer uncertainty words.
- Gram anchoring lowered Gram distance by about 72% against plain SDPO. It
  did not raise accuracy against plain SDPO or the KL penalty.
- Every run used one seed, and the evaluation saved no per-problem results,
  so there are no error bars. The differences among the three trained runs
  may be noise.
- Training accuracy did not rise during any run, and the learning rate was
  not tuned. The accuracy drop may partly reflect the training settings.

## Differences from the proposal and from Kim et al. (2026)

- **Thinking mode is off.** With thinking on and a 4,096-token limit, 97% of
  attempts in a one-step timing test were cut off before a final answer.
- **Sampling settings.** Evaluation used temperature 0.6, top-p 0.95, and
  top-k 20. Kim et al. list those for thinking mode, and 0.7 and 0.8 for
  non-thinking mode.
- **Scale.** Kim et al. report their main results on 7B and 8B models with
  full fine-tuning, larger batches, and longer responses.

## How these runs were made

Hardware was one rented machine with four RTX 4090 GPUs (24 GB each).
Training took 8.6, 8.5, and 8.9 hours for the three runs.

```bash
git clone https://github.com/brianonieal/NLP-Final-Project
cd NLP-Final-Project
pip install -e .

# Build the shared probe file once.
python -m gram_sdpo.evaluation.evaluate --config configs/sdpo.yaml --checkpoints base \
    --override model.enable_thinking=false eval.batch_size=2 \
    eval.samples_per_problem=1 eval.max_problems=1 \
    train.output_dir=runs/probe_build eval.probe_file=runs/probes.json

# One job per GPU.
CUDA_VISIBLE_DEVICES=0 SDPO_CHECKPOINTS="final" bash scripts/run_plan.sh sdpo
CUDA_VISIBLE_DEVICES=1 bash scripts/run_plan.sh sdpo_kl
CUDA_VISIBLE_DEVICES=2 bash scripts/run_plan.sh sdpo_gram 1.0
CUDA_VISIBLE_DEVICES=3 python -m gram_sdpo.evaluation.evaluate --config configs/sdpo.yaml \
    --checkpoints base --override rollout.batch_size=8 eval.batch_size=2 \
    train.save_every=5 eval.probe_file=runs/probes.json \
    model.enable_thinking=false train.output_dir=runs/sdpo

bash scripts/run_plan.sh report
```

## What is not in this folder

The trained adapter weights (about 26 MB per run) and the optimizer state are
not in the repository, which keeps model files out. Brian Onieal has them.
