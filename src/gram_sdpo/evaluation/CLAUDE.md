# evaluation

Scoring checkpoints. Imports `config`, `data`, `modeling`, `objectives`, `scoring`,
and `utils` (including `utils/samples.py`), plus `ScoreFn` and `_mean` from `training/train.py`.

| File | Contents |
| --- | --- |
| `evaluate.py` | `eval_settings`, `check_budget`, `heldout_problems`, `benchmark_problems`, `sample_benchmark`, `evaluate_benchmark`, `load_or_build_probes`, `summarize_drift`, `evaluate_checkpoint`, `checkpoint_folders`, `main` |

Run it with `python -m gram_sdpo.evaluation.evaluate --config C --checkpoints base step-00020 ...`.
Add `--drift-only` to skip the benchmarks and only measure drift on the probes
(cheap, so `--checkpoints all` gives the drift curve over training).

## Metrics

- `acc_at_k`: accuracy averaged over k samples per problem, then over problems.
  This is the paper's Acc@16.
- `pass_at_k`: the share of problems with at least one correct sample.
- `mean_response_tokens`, `mean_epistemic_tokens`, and `unfinished_fraction`.
- `gram_distance`: the mean Gram loss between the student and base on the probes.
- `drift`: `{str(state): {"gram", "gram_std", "cka", "cka_std"}}` for every
  hidden state, from `layer_drift` on each probe. Mean and population std
  (`statistics.pstdev`) over probes, tokens never pooled across probes;
  non-finite values are left out, and `None` when none are left.
- The `"heldout"` benchmark is the in-domain split from `split_train_heldout`.
  Other names go to `load_problems`.

## Invariants

- Probes are sampled once from the **base** model, saved to `eval.probe_file`,
  and tagged with the model name. Every checkpoint is measured on the same text.
- `"base"` must come first in `--checkpoints`, before any adapter is loaded.
- Existing `<run>/eval/<checkpoint>.json` files are skipped unless `--force`,
  but only when their `max_new_tokens` matches `eval.max_new_tokens` (a file
  without the key counts as 4096). Otherwise `check_budget` raises
  `BudgetMismatchError`.
- Every result JSON records `eval_settings(config)`: `max_new_tokens`,
  `samples_per_problem`, `temperature`, `top_p`, `top_k`.
- Samples go to `<run>/eval/<checkpoint>/<benchmark>.jsonl.gz` (format in
  `utils/samples.py`), written to a temporary name and then renamed. A
  complete file with the same problems, k, and budget is reused instead of
  sampled again, unless `--force`. Benchmark metrics are always computed from
  the records by `sample_metrics`.
- `--drift-only` writes `<run>/drift/<checkpoint>.json` (same keys, including
  `drift`, with empty `benchmarks`) and loads only the held-out split, for the
  probes. It never starts vLLM, saves no samples, and skips `check_budget`,
  since it samples nothing. It never touches `<run>/eval`, so a later full evaluation is not
  skipped. `analysis/report.py` reads it only for `drift_by_layer.csv`, never
  for the main table.
- The output JSON keys (`benchmarks.<name>.<metric>`, `gram_distance`, `drift`,
  `run`, `checkpoint`, `step`, `gram_weight`, `kl_weight`, `seed`) are read by
  `analysis/report.py`.
