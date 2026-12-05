# evaluation

Scoring checkpoints. Imports `config`, `data`, `modeling`, `objectives`, `scoring`,
and `utils`, plus `ScoreFn` and `_mean` from `training/train.py`.

| File | Contents |
| --- | --- |
| `evaluate.py` | `heldout_problems`, `benchmark_problems`, `evaluate_benchmark`, `load_or_build_probes`, `evaluate_checkpoint`, `checkpoint_folders`, `main` |

Run it with `python -m gram_sdpo.evaluation.evaluate --config C --checkpoints base step-00020 ...`.
Add `--drift-only` to skip the benchmarks and only measure drift on the probes
(cheap, so `--checkpoints all` gives the drift curve over training).

## Metrics

- `acc_at_k`: accuracy averaged over k samples per problem, then over problems.
  This is the paper's Acc@16.
- `pass_at_k`: the share of problems with at least one correct sample.
- `mean_response_tokens`, `mean_epistemic_tokens`, and `unfinished_fraction`.
- `gram_distance`: the mean Gram loss between the student and base on the probes.
- The `"heldout"` benchmark is the in-domain split from `split_train_heldout`.
  Other names go to `load_problems`.

## Invariants

- Probes are sampled once from the **base** model, saved to `eval.probe_file`,
  and tagged with the model name. Every checkpoint is measured on the same text.
- `"base"` must come first in `--checkpoints`, before any adapter is loaded.
- Existing `<run>/eval/<checkpoint>.json` files are skipped unless `--force`.
- `--drift-only` writes `<run>/drift/<checkpoint>.json` (same keys, empty
  `benchmarks`) and loads only the held-out split, for the probes. It never
  touches `<run>/eval`, so a later full evaluation is not skipped, and
  `analysis/report.py` does not read it.
- The output JSON keys (`benchmarks.<name>.<metric>`, `gram_distance`, `run`,
  `checkpoint`, `step`, `gram_weight`, `kl_weight`, `seed`) are read by
  `analysis/report.py`.
