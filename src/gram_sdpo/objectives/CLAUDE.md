# objectives

The loss terms: this project's research contribution. Imports `config`, `data`,
`modeling`, `scoring`, and `utils`.

| File | Contents |
| --- | --- |
| `losses.py` | `token_divergence` (`"kl"` / `"jsd"`, optional top-K + tail bin), `gram_matrix`, `gram_loss`, `sample_token_indices` |
| `sdpo.py` | `choose_solution`, `teacher_solution`, `teacher_prompt_ids`, `encode_prompt`, `forward_response`, `context_limit`, `fits_context`, `example_losses`, `gram_distance` |

`losses.py` works on plain tensors and is tested without a model (`tests/test_losses.py`).

## The per-example loss (`example_losses`)

```
total = sdpo + kl_weight * kl + gram_weight * gram
```

There are up to three forward passes over the same weights:
1. Student (adapters on) on `x, y`. Carries gradients.
2. Self-teacher (adapters off) on `x, s, y`. Gives the SDPO target.
3. Base (adapters off) on `x, y`. Gives the KL target and the Gram anchor. Runs
   only if KL is on, or Gram is on with `gram_target == "base"`.

A term is on when its weight is > 0. With `gram_target == "teacher"`, the anchor
hidden states come from pass 2.

## Invariants

- Targets are detached. Gradients flow only through the student.
- Each no-grad pass is reduced to its loss term and deleted before the next, so
  only one full set of teacher/base logits sits next to the student's in memory.
- `forward_response` logits row `t` predicts response token `t`.
- Top-K uses the **student's** top tokens, with the rest in one tail bin.
- `gram_loss` is the mean squared difference of L2-normalized Gram matrices,
  averaged over `gram_layers`. It is computed on a sorted random sample of
  `gram_tokens` response tokens.
- `example_losses` returns `None` (skip) when the response has fewer than 2
  tokens or the teacher input exceeds the context.
- `choose_solution`: a correct attempt is its own solution. A wrong attempt gets a
  random correct rollout from its group. It returns `(text, source)` with source
  `"self"` or `"group"`, or `None` if none are correct.
- `teacher_solution` (s as the teacher sees it: `strip_thinking` unless
  `loss.solution_includes_thinking`), `teacher_prompt_ids`, and `fits_context` are
  shared by `example_losses` and `training/train.py`'s solution metrics. Change
  them here, not in either caller, so logging and training can't disagree.
- `gram_distance` (Experiment 1's drift measure) uses the same layers and token
  count as the loss, with a fixed `manual_seed(0)` sample.
- `config.validate()` limits `divergence` to `{"kl", "jsd"}` and `gram_target` to
  `{"base", "teacher"}`.
