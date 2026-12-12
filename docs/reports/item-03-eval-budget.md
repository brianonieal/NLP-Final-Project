<!-- GenAI disclosure: Claude (Anthropic) generated this file. Not yet reviewed by a person. -->
# Item 3: longer evaluation budget

## Branch and commits

Branch `eval/long-budget`, created from `rkhandp1/thinking-reruns` at `7a1b17c`.
Nothing was pushed to Rajiv's branch, and no PR was opened or merged.

| Commit | What |
| --- | --- |
| `0aefa07` | Save samples, record settings, refuse budget mismatches (evaluate.py, utils/samples.py) |
| `dbf425c` | `budget_curve` command; `report.py` columns |
| `90959d3` | `run_plan.sh`: split train and eval settings, input guard, header |
| `3f07a34` | Tests |
| `e1d5390` | README |
| this report | `docs/reports/item-03-eval-budget.md` |

## Files changed

- `src/gram_sdpo/utils/samples.py` (new): the sample-file format, its atomic write and read, `sample_metrics`, `is_complete`, and `LEGACY_MAX_NEW_TOKENS = 4096`.
- `src/gram_sdpo/evaluation/evaluate.py`: `eval_settings`, `check_budget`/`BudgetMismatchError`, `sample_benchmark`, per-benchmark resume in `evaluate_benchmark`, `samples_dir`/`resume` in `evaluate_checkpoint`, plus 2 small edits in `main()`.
- `src/gram_sdpo/analysis/budget_curve.py` (new): the truncation-curve CLI.
- `src/gram_sdpo/analysis/report.py`: `max_new_tokens` column; `unfinished_fraction` per benchmark.
- `scripts/run_plan.sh`: eval-only settings, the guard, and the header.
- `tests/test_eval_budget.py` (new): 7 tests.
- `pyproject.toml`: adds the `gram-sdpo-budget-curve` script.
- `README.md` and the `CLAUDE.md` files (package, evaluation, analysis, utils): describe the new behaviour.

## How each change was done

1. **Settings recorded.** `evaluate_checkpoint` merges `eval_settings(config)` (`max_new_tokens`, `samples_per_problem`, `temperature`, `top_p`, `top_k`) into its result as top-level keys, so every `<run>/eval/<checkpoint>.json` has them.
2. **Budget mismatch.** In `main()`, an existing result is skipped only after `check_budget(out_file, config)` passes. A missing key counts as 4096. On a mismatch it raises `BudgetMismatchError`, and the message names both budgets and says to use `--force`. `--force` still re-evaluates.
3. **Samples and resume.** `evaluate_checkpoint(..., samples_dir=out_dir / name)` writes `<run>/eval/<checkpoint>/<benchmark>.jsonl.gz`. Each line has `problem`, `sample`, `tokens`, `finished`, `correct`, `epistemic`, `text`, and `max_new_tokens`.
   - Files are written to `<name>.tmp.<pid>` and then moved into place with `os.replace`. A file at the final name is therefore always complete.
   - Before sampling, `is_complete` checks that the existing file has exactly k samples for each problem and the same budget. If it does, the metrics are recomputed from the file and nothing is sampled. Otherwise the benchmark is sampled again.
   - Fresh metrics also come from the saved records, through `sample_metrics`, so resumed and fresh numbers use the same code.
   - `<checkpoint>.json` is still written at the end. `report.py`'s `*/eval/*.json` glob does not match files inside the sample folders.
4. **Truncation curve.** Run `python -m gram_sdpo.analysis.budget_curve --run <run> --checkpoint base [--caps ...]`.
   - It applies the given rule: at cap C, a sample is unchanged if `finished` and `tokens <= C`; otherwise it counts as unfinished and wrong.
   - It prints Acc@k and `unfinished_fraction` for caps 4096/8192/16384/24576/32768, plus the full budget.
   - It writes `<run>/eval/<checkpoint>/budget_curve.csv`.
5. **report.py.** `BASE_COLUMNS` gains `max_new_tokens`, filled with 4096 when a file does not have it. `BENCHMARK_METRICS` gains `unfinished_fraction`, giving columns such as `aime24_unfinished_fraction`.
6. **run_plan.sh.**
   - `SHARED` no longer carries `gpu_memory_utilization` or `EVAL_TOKENS`.
   - `TRAIN_ONLY` holds `inference.gpu_memory_utilization=${VLLM_MEM:-0.5}`.
   - `EVAL_ONLY` holds `inference.gpu_memory_utilization=${EVAL_VLLM_MEM:-0.85}`, `eval.max_new_tokens=${EVAL_TOKENS}` (default 32768 when THINKING=true, otherwise unset so the config value applies), and `eval.samples_per_problem=${EVAL_K}` when set.
   - `train_and_eval` passes `TRAIN_ONLY` to train and `EVAL_ONLY` to evaluate. `base` gets `EVAL_ONLY`, and `timing` gets `TRAIN_ONLY`.
   - The guard exits with a message unless THINKING is exactly `true` or `false` and DIVERGENCE is `kl` or `jsd`.
   - The header documents the new variables and says to run `base` first and alone (it builds `probes_think.json`), then one process per GPU with `CUDA_VISIBLE_DEVICES=0..3`. The usage printout now covers lines 4–48.
7. **Tests** (`tests/test_eval_budget.py`, tiny GPT-2, HF engine):
   - settings recorded;
   - the sample file layout, with no temp files left;
   - interrupted resume: a crash in the second benchmark, then a rerun samples only that benchmark, ignores a leftover `.tmp` file, and a third run samples nothing;
   - a budget or k change resamples, and `resume=False` resamples;
   - `main()`: a legacy file without the key raises, `--force` replaces it, a matching file is skipped, and a 16-vs-8 budget raises;
   - the budget curve on a hand-made file, checked against exact numbers, including a 20000-token benchmark whose caps above 20000 are left out, plus the CSV;
   - the report columns.

## Deviations

- **`--drift-only` does not exist on this branch.** It comes with PR #11. The sample-writing code sits inside the per-benchmark loop, and drift-only passes `benchmarks={}`, so after the merge it samples nothing and writes no sample files. At merge time, also guard the budget check with `if not args.drift_only: check_budget(out_file, config)`. Without the guard, an old drift file without the key counts as 4096 and would raise under a 32768 budget.
- **Each sample line also stores `max_new_tokens`.** The spec's field list doesn't include it, but resume needs it to tell whether a saved file matches the budget. Gzip makes the cost negligible.
- **`--force` also ignores saved sample files and resamples everything.** Otherwise `--force` would not actually re-evaluate. As a result, a `--force` run that is interrupted does not resume. Rerun it without `--force` to resume.
- **Caps above the sampled budget are left out of the curve** and logged. Their numbers cannot be known from the file: a sample cut off at the budget might have finished with more room. With a 32768 budget, every listed cap is shown.
- **`ROLLOUT_TOKENS` and `TRAIN_TOKENS` still go to both commands.** Evaluation needs `loss.train_max_tokens` because it caps the probe length. Only the vLLM memory share and the eval limits were split out.
- **The shared format lives in `utils/samples.py`.** `analysis/` may not import torch or `evaluation/`, and that file is the one place both may import from.
- **Disclosure headers on new files say "Not yet reviewed by a person".**

## Open issues

- **Merge with PR #11.** Both branches change the `evaluate_checkpoint(...)` call in `main()`. Resolve it as:
  ```python
  sampler = None if args.drift_only else make_sampler(config)
  ...
  results = evaluate_checkpoint(
      model,
      tokenizer,
      config,
      benchmarks,
      probes,
      sampler=sampler,
      samples_dir=out_dir / name,
      resume=not args.force,
  )
  ```
  After the merge, `out_dir` is `drift/` for drift-only, but no samples are written there.
- **vLLM context length.** At evaluation it is 32768 + 2048 = 34816 (`default_max_model_len`). That is under Qwen3-1.7B's 40960 positions, but it has not been tried on a GPU.
- **GPU memory.** With `EVAL_VLLM_MEM=0.85`, the HF copy of the model (about 3.4 GB in bf16, used for Gram distance) must fit in the other 15%. That is fine on 48–80 GB cards but tight on 24 GB. If evaluation runs out of memory, lower it, for example to `EVAL_VLLM_MEM=0.75`.
- **Mismatches surface late.** `check_budget` runs inside the checkpoint loop, after vLLM and the model load, so a mismatch costs a few minutes before the error. Moving it earlier would mean touching more of `main()`.
- **Exact reproducibility after a resume.** With the HF engine, skipping a finished benchmark changes the torch RNG state for the benchmarks after it, so a resumed run is valid but not bit-identical to an uninterrupted one.
- **Mixed budgets in a results table.** The old 4096-token thinking-off results in `results/` show `max_new_tokens=4096` in the report. Don't compare them with 32768-token rows without saying so.

## Test and ruff results

- `pytest`: **115 passed** (108 existing + 7 new), 0 failed.
- `ruff check src tests`: **All checks passed.**
- `ruff format --check src tests`: clean.
- `run_plan.sh` was dry-run with a stub `python`. It printed the expected override lists for `base`, `sdpo_gram 1.0` with `EVAL_K=8`, and thinking-off `sdpo_kl`. `THINKING=True` and `DIVERGENCE=js` each exit 1 with a message.

## Commands for the vast.ai instance

Setup:
```bash
git clone https://github.com/brianonieal/NLP-Final-Project.git && cd NLP-Final-Project
git checkout eval/long-budget
pip install -e ".[vllm]" && pip install -e ".[dev]"
export RUNS=runs THINKING=true ENGINE=vllm DIVERGENCE=jsd
bash scripts/run_plan.sh prepare
```
`base` calibration, first and alone. It also writes `runs/probes_think.json`:
```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_plan.sh base 2>&1 | tee base.out
```
Budget curve, which writes `runs/sdpo_think_jsd/eval/base/budget_curve.csv`:
```bash
python -m gram_sdpo.analysis.budget_curve --run runs/sdpo_think_jsd --checkpoint base
```
Parallel runs, one GPU each. Each one resumes if it is restarted:
```bash
CUDA_VISIBLE_DEVICES=0 nohup bash scripts/run_plan.sh sdpo          > sdpo.out   2>&1 &
CUDA_VISIBLE_DEVICES=1 nohup bash scripts/run_plan.sh sdpo_kl       > kl.out     2>&1 &
CUDA_VISIBLE_DEVICES=2 nohup bash scripts/run_plan.sh sdpo_gram 1.0 > gram1.out  2>&1 &
CUDA_VISIBLE_DEVICES=3 nohup bash scripts/run_plan.sh sdpo_gram 0.1 > gram01.out 2>&1 &
bash scripts/run_plan.sh report
```
The `sdpo` piece lists `base` first. It finds `base.json` from the calibration step with the same budget and skips it.

## For Rajiv: `run_plan.sh`

- The defaults are unchanged (THINKING=false, ENGINE=hf, DIVERGENCE=kl), and `eval.max_new_tokens` in the configs stays 4096.
- Training no longer sees `EVAL_TOKENS`. Before, it raised vLLM's `max_model_len` during training as well. Training still uses `VLLM_MEM` (0.5).
- Evaluation now defaults to `gpu_memory_utilization=0.85` with every engine. HF ignores it.
- New variables: `EVAL_VLLM_MEM`, `EVAL_K`. `EVAL_TOKENS` now defaults to 32768 when THINKING=true.
- The script now exits early on a typo such as `THINKING=True` or `DIVERGENCE=js`. Before, those silently made `_think`-less or `_js` run folders.
- If you rerun an older thinking-on folder that was evaluated at 4096, evaluation now stops with `BudgetMismatchError`. Pass `--force` or move the old JSON away.
