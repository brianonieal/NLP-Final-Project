# objectives

The loss terms: this project's research contribution. Imports `config`, `data`,
`modeling`, `scoring`, and `utils`.

| File | Contents |
| --- | --- |
| `losses.py` | `token_divergence` (`"kl"` / `"jsd"`, optional top-K + tail bin), `gram_matrix`, `gram_loss`, `linear_cka` (debiased), `sample_token_indices` |
| `sdpo.py` | `choose_solution`, `teacher_solution`, `teacher_prompt_ids`, `encode_prompt`, `input_norm`, `forward_response`, `context_limit`, `fits_context`, `example_losses`, `gram_distance`, `hidden_state_count`, `layer_drift` |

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
- `loss.gram_norm` is applied in `forward_response` only, so the student pass,
  both anchors and `gram_distance` share it. Qwen3-1.7B returns 29 hidden states
  for 28 decoder layers: state 0 is the embeddings, state `i` is the raw input to
  decoder layer `i`, and state `-1` is the final RMSNorm's output. With
  `"input_norm"` (the default), state `i` goes through the full
  `layers[i].input_layernorm` (state `-2` through `layers[-1]`); state `-1` is
  already normalized and is left alone. `gram_matrix` L2-normalizes tokens, so
  only the norm's learned per-channel weight changes the Gram matrix. GPT-2 (the
  test model) has no `input_layernorm`: tests use `gram_norm="none"`, and
  `"input_norm"` at a raw layer raises.
- Top-K uses the **student's** top tokens, with the rest in one tail bin.
- `gram_loss` is the mean squared difference of L2-normalized Gram matrices,
  averaged over `gram_layers`. It is computed on a sorted random sample of
  `gram_tokens` response tokens.
- `example_losses` returns `None` (skip) when the response has fewer than 2
  tokens or the teacher input exceeds the context.
- `choose_solution`: a correct attempt is its own solution. A wrong attempt gets a
  random correct rollout from its group. It returns `(text, source)` with source
  `"self"` or `"group"`, or `None` if none are correct.
  With `loss.solution_excludes_self` (default off), a correct attempt borrows another correct
  rollout instead, and is skipped when there is none.
- `teacher_solution` (s as the teacher sees it: `strip_thinking` unless
  `loss.solution_includes_thinking`), `teacher_prompt_ids`, and `fits_context` are
  shared by `example_losses` and `training/train.py`'s solution metrics. Change
  them here, not in either caller, so logging and training can't disagree.
- `gram_distance` (Experiment 1's drift measure) uses the same layers and token
  count as the loss, with a fixed `manual_seed(0)` sample.
- `linear_cka` is measurement only (detached, float64). It uses the unbiased
  HSIC estimator (Song et al. 2012), so unrelated representations score near 0
  even with fewer tokens than features; it can be slightly negative.
- `layer_drift` is the per-layer drift scan: for every hidden state
  (`hidden_state_count(model)` = `num_hidden_layers + 1`, 29 for Qwen3-1.7B; no
  config option) it returns `(gram_loss, linear_cka)` between student and base.
  It runs exactly one student pass and one base pass, and uses the same prompt,
  truncation, `gram_norm` features and fixed `manual_seed(0)` token sample as
  `gram_distance`, drawn once for all layers. CKA gets no per-token L2
  normalization, and is NaN below 4 tokens. `gram_distance` is unchanged (mean
  over `gram_layers`), so `results/` stays comparable.
- `config.validate()` limits `divergence` to `{"kl", "jsd"}`, `gram_target` to
  `{"base", "teacher"}`, and `gram_norm` to `{"none", "input_norm"}`.
