<!-- GenAI disclosure: Claude (Anthropic) generated this file from the run
     outputs in this folder. Brian Onieal reviewed it. -->

# Results: Qwen3-1.7B, thinking off

These are the outputs of Experiments 1 and 2. Ten training runs and thirteen
evaluations ran in two rounds on rented GPUs:

- **Round 1**, November 30 and December 1, 2026 (UTC), from commit `d462f6a`:
  the three runs at seed 0 with the KL form of the SDPO loss, and one test of
  the untrained model.
- **Round 2**, December 1 to 3, 2026 (UTC), from commit `4025a14`: the same
  three runs at seed 1, Gram anchoring at weight 0.1, the three runs again
  with the Jensen-Shannon (JS) form of the SDPO loss, and two more tests of
  the untrained model.

## What ran

| Run folder | SDPO loss | Seed | What it is |
| --- | --- | --- | --- |
| `sdpo/` | KL | 0 | SDPO with no regularizer. Also holds test 1 of the untrained model (`eval/base.json`). |
| `sdpo_kl/` | KL | 0 | SDPO plus the KL penalty baseline, weight 0.1. |
| `sdpo_gram_w1.0/` | KL | 0 | SDPO plus Gram anchoring to the base model, weight 1.0, final layer. |
| `sdpo_gram_w0.1/` | KL | 0 | The same with weight 0.1. |
| `sdpo_s1/` | KL | 1 | SDPO, seed 1. Also holds test 2 of the untrained model. |
| `sdpo_kl_s1/` | KL | 1 | SDPO plus the KL penalty, seed 1. |
| `sdpo_gram_w1.0_s1/` | KL | 1 | SDPO plus Gram anchoring at weight 1.0, seed 1. |
| `sdpo_jsd/` | JS | 0 | SDPO with the JS divergence in the SDPO loss. |
| `sdpo_kl_jsd/` | JS | 0 | The same plus the KL penalty, weight 0.1. |
| `sdpo_gram_w1.0_jsd/` | JS | 0 | The same plus Gram anchoring, weight 1.0. |
| `sdpo_s2/` | n/a | 2 | Test 3 of the untrained model only. No seed 2 training ran. |

"SDPO loss" is the divergence between the student and the self-teacher. The
KL penalty and Gram anchoring are separate terms that tie the student to the
base model, and they are the same in the KL and JS runs.

Each run trained LoRA adapters (rank 16) for 100 steps, with 16 questions per
step, 4 attempts per question, and a learning rate of 1e-4. Each `config.yaml`
records every setting the run used.

Each evaluation samples 16 answers per problem on 100 held-out DAPO-Math
problems, the 30 AIME24 problems, and the 40 AMC23 problems.

## Results

Acc@16 is the share of the 16 sampled answers per problem that are correct.
Gram distance is measured on the 32 saved probes in `probes.json`.

| Run | SDPO loss | Seed | In-domain Acc@16 | AIME24 Acc@16 | AMC23 Acc@16 | Gram distance |
| --- | --- | --- | --- | --- | --- | --- |
| Untrained model, test 1 | n/a | 0 | 30.7% | 11.5% | 45.5% | 0.00000 |
| Untrained model, test 2 | n/a | 1 | 31.9% | 12.5% | 45.2% | 0.00000 |
| Untrained model, test 3 | n/a | 2 | 30.9% | 12.9% | 45.9% | 0.00000 |
| SDPO | KL | 0 | 24.1% | 7.3% | 40.9% | 0.00448 |
| SDPO | KL | 1 | 21.6% | 6.7% | 39.1% | 0.00464 |
| SDPO + KL penalty (0.1) | KL | 0 | 23.4% | 6.3% | 38.6% | 0.00411 |
| SDPO + KL penalty (0.1) | KL | 1 | 25.6% | 7.7% | 42.2% | 0.00379 |
| SDPO + Gram anchoring (1.0) | KL | 0 | 23.1% | 4.0% | 40.2% | 0.00125 |
| SDPO + Gram anchoring (1.0) | KL | 1 | 22.6% | 6.7% | 41.1% | 0.00096 |
| SDPO + Gram anchoring (0.1) | KL | 0 | 20.9% | 5.2% | 41.6% | 0.00238 |
| SDPO | JS | 0 | 25.3% | 6.9% | 40.3% | 0.00074 |
| SDPO + KL penalty (0.1) | JS | 0 | 28.0% | 10.4% | 46.3% | 0.00029 |
| SDPO + Gram anchoring (1.0) | JS | 0 | 24.9% | 7.7% | 40.8% | 0.00019 |

The same numbers averaged over the evaluations of each kind. The number in
brackets is the difference, in points, from the mean of the three tests of
the untrained model.

| Run | SDPO loss | Evaluations | In-domain | AIME24 | AMC23 | Mean Gram distance |
| --- | --- | --- | --- | --- | --- | --- |
| Untrained model | n/a | 3 | 31.2% | 12.3% | 45.5% | 0.00000 |
| SDPO | KL | 2 | 22.8% (-8.4) | 7.0% (-5.3) | 40.0% (-5.5) | 0.00456 |
| SDPO + KL penalty (0.1) | KL | 2 | 24.5% (-6.7) | 7.0% (-5.3) | 40.4% (-5.1) | 0.00395 |
| SDPO + Gram anchoring (1.0) | KL | 2 | 22.8% (-8.4) | 5.3% (-7.0) | 40.6% (-4.9) | 0.00110 |
| SDPO + Gram anchoring (0.1) | KL | 1 | 20.9% (-10.3) | 5.2% (-7.1) | 41.6% (-4.0) | 0.00238 |
| SDPO | JS | 1 | 25.3% (-5.9) | 6.9% (-5.4) | 40.3% (-5.2) | 0.00074 |
| SDPO + KL penalty (0.1) | JS | 1 | 28.0% (-3.2) | 10.4% (-1.9) | 46.3% (+0.7) | 0.00029 |
| SDPO + Gram anchoring (1.0) | JS | 1 | 24.9% (-6.3) | 7.7% (-4.6) | 40.8% (-4.7) | 0.00019 |

Pass@16 is the share of problems with at least one correct answer in 16.

| Run | SDPO loss | Seed | In-domain Pass@16 | AIME24 Pass@16 | AMC23 Pass@16 |
| --- | --- | --- | --- | --- | --- |
| Untrained model, test 1 | n/a | 0 | 69.0% | 30.0% | 85.0% |
| Untrained model, test 2 | n/a | 1 | 74.0% | 43.3% | 85.0% |
| Untrained model, test 3 | n/a | 2 | 67.0% | 33.3% | 87.5% |
| SDPO | KL | 0 | 60.0% | 26.7% | 70.0% |
| SDPO | KL | 1 | 57.0% | 30.0% | 72.5% |
| SDPO + KL penalty (0.1) | KL | 0 | 60.0% | 20.0% | 70.0% |
| SDPO + KL penalty (0.1) | KL | 1 | 61.0% | 23.3% | 72.5% |
| SDPO + Gram anchoring (1.0) | KL | 0 | 58.0% | 13.3% | 75.0% |
| SDPO + Gram anchoring (1.0) | KL | 1 | 57.0% | 23.3% | 70.0% |
| SDPO + Gram anchoring (0.1) | KL | 0 | 54.0% | 13.3% | 77.5% |
| SDPO | JS | 0 | 55.0% | 16.7% | 72.5% |
| SDPO + KL penalty (0.1) | JS | 0 | 65.0% | 33.3% | 80.0% |
| SDPO + Gram anchoring (1.0) | JS | 0 | 63.0% | 23.3% | 72.5% |

| Run | SDPO loss | Seed | Mean response tokens (in-domain / AIME24 / AMC23) | Uncertainty words per response (in-domain / AIME24 / AMC23) |
| --- | --- | --- | --- | --- |
| Untrained model, test 1 | n/a | 0 | 2024 / 2598 / 1474 | 1.02 / 1.70 / 0.93 |
| Untrained model, test 2 | n/a | 1 | 2044 / 2496 / 1493 | 0.93 / 1.81 / 0.96 |
| Untrained model, test 3 | n/a | 2 | 2028 / 2594 / 1462 | 0.99 / 1.70 / 0.89 |
| SDPO | KL | 0 | 1075 / 1303 / 863 | 0.25 / 0.34 / 0.16 |
| SDPO | KL | 1 | 1108 / 1292 / 865 | 0.22 / 0.33 / 0.19 |
| SDPO + KL penalty (0.1) | KL | 0 | 1049 / 1241 / 861 | 0.28 / 0.41 / 0.20 |
| SDPO + KL penalty (0.1) | KL | 1 | 1134 / 1378 / 920 | 0.23 / 0.30 / 0.23 |
| SDPO + Gram anchoring (1.0) | KL | 0 | 1093 / 1323 / 918 | 0.25 / 0.29 / 0.21 |
| SDPO + Gram anchoring (1.0) | KL | 1 | 1054 / 1264 / 854 | 0.18 / 0.18 / 0.23 |
| SDPO + Gram anchoring (0.1) | KL | 0 | 1022 / 1206 / 827 | 0.21 / 0.27 / 0.13 |
| SDPO | JS | 0 | 1197 / 1392 / 968 | 0.28 / 0.35 / 0.28 |
| SDPO + KL penalty (0.1) | JS | 0 | 1417 / 1736 / 1080 | 0.43 / 0.64 / 0.47 |
| SDPO + Gram anchoring (1.0) | JS | 0 | 1151 / 1344 / 900 | 0.30 / 0.38 / 0.21 |

`results.csv` and `results.md` hold every number in one table.

## What the numbers show and do not show

- **The untrained model's Acc@16 is stable.** Its three tests range from
  30.7% to 31.9% in-domain, 11.5% to 12.9% on AIME24, and 45.2% to 45.9%
  on AMC23. Pass@16 moves more, from 30.0% to 43.3% on AIME24, because it
  counts whole problems out of 30.
- **SDPO lowered accuracy on all three test sets with both KL and JS,**
  including the in-domain held-out problems. Responses got shorter and used
  fewer uncertainty words.
- **Gram anchoring lowered Gram distance in every setting, and accuracy did
  not improve beyond the gap between seeds in any.** Against plain SDPO, the
  drop in Gram distance was
  72% and 79% in the two KL seeds,
  75% with JS, and 47% at weight 0.1.
- **JS moved the model much less than KL and still lost accuracy.** Plain
  SDPO ended at a Gram distance of 0.00074 with JS and 0.00448 with KL at
  the same seed. The JS run lost about as much as the KL runs on AIME24 and
  AMC23, and somewhat less in-domain. Gram distance on these probes does not
  track the accuracy loss.
- **JS with the KL penalty is the only trained run close to the untrained
  model on all three test sets.** It also kept the longest responses and the
  most uncertainty words of any trained run. It is one seed and has not been
  repeated. The training logs do not explain it: over the last 10 steps the
  weighted penalty was 4% of the SDPO loss in that run, and 4% and 3%
  in the two KL runs with the same penalty.
- **There are no error bars.** The KL runs have two seeds, the JS runs and
  Gram weight 0.1 have one, and the evaluation saved no per-problem results.
  The three KL-trained versions differ from each other by about as much as
  one version differs between its two seeds.
- **Training accuracy fell in every run.** Mean training accuracy over the
  last 10 steps was below the first 10 steps in all ten runs, and the learning
  rate was not tuned. None of these runs shows in-domain accuracy rising, so
  the accuracy drop may partly reflect the training settings.

## Differences from the proposal and from the papers

- **Thinking mode is off.** With thinking on and a 4,096-token limit, 97% of
  attempts in a one-step timing test were cut off before a final answer.
- **Divergence.** The proposal gives the SDPO loss as KL(student || teacher),
  which is Equation 1 of the SDPO paper (Hübotter et al., 2026). That paper's
  section on stability says it uses the symmetric JS divergence in practice.
  Both forms ran here, JS at one seed.
- **Sampling settings.** Evaluation used temperature 0.6, top-p 0.95, and
  top-k 20. Kim et al. (2026) list those for thinking mode, and 0.7 and 0.8
  for non-thinking mode.
- **Scale.** Kim et al. report their main results on 7B and 8B models with
  full fine-tuning, larger batches, and longer responses.

## How these runs were made

Each round used one rented machine with four RTX 4090 GPUs (24 GB each), one
job per GPU. Training took between 8.5 and 10.9 hours per run.

```bash
git clone https://github.com/brianonieal/NLP-Final-Project
cd NLP-Final-Project
pip install -e .
bash scripts/run_plan.sh prepare

# Round 1: seed 0 with the KL form, and test 1 of the untrained model.
CUDA_VISIBLE_DEVICES=0 SDPO_CHECKPOINTS="final" bash scripts/run_plan.sh sdpo
CUDA_VISIBLE_DEVICES=1 bash scripts/run_plan.sh sdpo_kl
CUDA_VISIBLE_DEVICES=2 bash scripts/run_plan.sh sdpo_gram 1.0
CUDA_VISIBLE_DEVICES=3 bash scripts/run_plan.sh base

# Round 2: seed 1 with the KL form.
SEED=1 CUDA_VISIBLE_DEVICES=0 SDPO_CHECKPOINTS="final" bash scripts/run_plan.sh sdpo
SEED=1 CUDA_VISIBLE_DEVICES=1 bash scripts/run_plan.sh sdpo_kl
SEED=1 CUDA_VISIBLE_DEVICES=2 bash scripts/run_plan.sh sdpo_gram 1.0

# Round 2: Gram weight 0.1, then tests 2 and 3 of the untrained model.
CUDA_VISIBLE_DEVICES=3 bash scripts/run_plan.sh sdpo_gram 0.1
SEED=1 CUDA_VISIBLE_DEVICES=3 bash scripts/run_plan.sh base
SEED=2 CUDA_VISIBLE_DEVICES=3 bash scripts/run_plan.sh base

# Round 2: seed 0 with the JS form.
DIVERGENCE=jsd CUDA_VISIBLE_DEVICES=0 SDPO_CHECKPOINTS="final" bash scripts/run_plan.sh sdpo
DIVERGENCE=jsd CUDA_VISIBLE_DEVICES=1 bash scripts/run_plan.sh sdpo_kl
DIVERGENCE=jsd CUDA_VISIBLE_DEVICES=2 bash scripts/run_plan.sh sdpo_gram 1.0

bash scripts/run_plan.sh report
```

These commands are for the code as it is now. Three things were different
when the runs were made:

- Both rounds ran before the package was split into subpackages, so the
  module names in the logs are the old ones (`gram_sdpo.train`, not
  `gram_sdpo.training.train`).
- Round 1 built the probe file with a one-problem evaluation of the untrained
  model. Later runs copy `probes.json` from this folder, which is what
  `prepare` does, so every run is measured on the same 32 probes.
- The JS runs used a copy of `scripts/run_plan.sh` made on the rented machine,
  with `loss.divergence=jsd` added to the settings and `_jsd` added to the run
  names. The `DIVERGENCE` setting was added to the script afterward and does
  the same thing. It has been checked with a dry run, not on a GPU.

## What is not in this folder

The trained adapter weights (about 26 MB per run) and the optimizer state are
not in the repository, which keeps model files out. Brian Onieal has them.
