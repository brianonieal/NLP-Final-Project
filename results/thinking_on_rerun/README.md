<!-- GenAI disclosure: Claude (Anthropic) generated this file from the run outputs in this folder. Not yet reviewed by a person. -->

# Results: Qwen3-1.7B, thinking on, rerun (December 8 and 9, 2026)

These rerun three of the thinking-on runs in `results/thinking_on` (branch
`results/thinking-on`) after the scoring fix in PR #16. Seed 0, JS divergence,
LoRA rank 32, learning rate 1e-4, 16,384-token training cap,
`loss.solution_excludes_self` off. Evaluations: 32,768 tokens, 16 samples per
problem, final checkpoint only. One job per GPU on 4x RTX 4090 (48 GB).
Training ran from commit `dc8664f`. Checkpoints and adapter weights are not
included.

**Scores use the current scoring rule**, from PR #16: a response the model
ended itself is scored by its last box, even without a closing `</think>`.
None of the three runs collapsed.

The base row in `results.md` and `results.csv` is the base evaluation from
`results/thinking_on/sdpo_think_jsd/eval/base.json` on branch
`results/thinking-on`, reused and not rerun. Its README says the scoring fix
changes no base sample.

| Run folder | What it is | Training hours | Step-100 evaluation hours |
| --- | --- | --- | --- |
| `sdpo_think_jsd` | SDPO | 7.2 | 4.1 |
| `sdpo_kl_think_jsd` | KL penalty 0.1 | 11.4 | 8.0 |
| `sdpo_gram_w100_think_jsd` | Gram weight 100 | 10.4 | 10.0 |

## Drift

Drift was measured while training ran, with `evaluate --drift-only` on a
fourth GPU, at every saved checkpoint (every 5 steps):

- `<run>/drift/step-*.json`: Gram distance and the per-layer scan at that step
- `drift_by_layer.csv`: every layer, every checkpoint, written by `report`
- `drift_over_training.csv`: final-layer Gram distance and CKA per checkpoint,
  for the three runs
