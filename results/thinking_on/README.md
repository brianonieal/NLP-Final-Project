<!-- GenAI disclosure: Claude (Anthropic) generated this file from the run
     outputs in this folder. Not yet reviewed by a person. -->

# Results: Qwen3-1.7B, thinking on (December 6 and 7, 2026)

Seed 0, JS divergence, LoRA rank 32, 16,384-token training cap. Evaluations:
32,768 tokens, 16 samples per problem. One job per GPU on 4x RTX 4090 (48 GB).
Training ran from commit `c8691b6`. Adapter weights are not included.

**Saved scores use the scoring rule from before PR #16**, which marks a
response wrong if it never closes `<think>`, even when the model ended it
itself. No base sample is affected. Nearly every sample of the collapsed runs
is, and at most 6 KL held-out samples are. To see the scores under the current rule:

    python scripts/rescore_samples.py --config configs/sdpo.yaml --runs results/thinking_on

| Run folder | What it is | Training hours | Step-100 evaluation hours |
| --- | --- | --- | --- |
| `sdpo_think_jsd` | SDPO, lr 1e-4. Collapsed. Also holds base (14.7 h) and steps 20 to 80 | 3.8 | 2.6 |
| `sdpo_lr3e-5_think_jsd` | SDPO, lr 3e-5. Collapsed | 3.5 | 1.4 |
| `sdpo_lr1e-5_think_jsd` | SDPO, lr 1e-5. Collapsed | 6.2 | 1.1 |
| `sdpo_gram_w10.0_think_jsd` | Gram weight 10. Collapsed | 4.1 | 1.5 |
| `sdpo_gram_w100.0_think_jsd` | Gram weight 100 | 10.0 | 7.6 |
| `sdpo_kl_think_jsd` | KL penalty 0.1 | 11.2 | 8.3 |
| `sdpo_nothinks_think_jsd` | SDPO, teacher sees the solution without its thinking. Stopped at step 79 | 9.1 | not evaluated |
| `sdpo_untagged_think_jsd`, `sdpo_kl_nothinks_think_jsd`, `sdpo_gram_w100.0_nothinks_think_jsd` | Stopped after step 1 | 0.2 | not evaluated |

## Reusing base in new runs

Copy only the probes and the base result, from the repo root, with `RUNS` set:

    mkdir -p $RUNS/sdpo_think_jsd/eval
    cp results/thinking_on/probes_think.json $RUNS/
    cp -r results/thinking_on/sdpo_think_jsd/eval/base results/thinking_on/sdpo_think_jsd/eval/base.json $RUNS/sdpo_think_jsd/eval/

Do not copy whole run folders into `$RUNS`. Evaluation skips any checkpoint
that already has a result file, so a new run in the same folder would keep
these old results.
