# analysis

Post-run tools that read files from run folders. Imports only `config` and
`utils` (`utils/samples.py` for the saved samples). No torch, so it runs on a laptop.

| File | Contents |
| --- | --- |
| `report.py` | `collect_rows`, `to_markdown`, `write_report`, `main`: every `<runs>/*/eval/*.json` → `results.csv` + `results.md` |
| `budget_curve.py` | `cap_records`, `budget_rows`, `format_table`, `write_csv`, `main`: saved samples → Acc@k and unfinished share at shorter caps, plus `<run>/eval/<checkpoint>/budget_curve.csv` |
| `timing.py` | `read_timing_run`, `project_hours`, `plan_hours`, `format_summary`, `main` |

Run them with:
- `python -m gram_sdpo.analysis.report --runs runs`
- `python -m gram_sdpo.analysis.timing --runs runs --plan configs/sdpo.yaml`
- `python -m gram_sdpo.analysis.budget_curve --run runs/<run> --checkpoint base`

## Coupling (by file format, not imports)

- `report.py` reads the eval JSON written by `evaluation/evaluate.py`.
  `BASE_COLUMNS` and `BENCHMARK_METRICS` choose the columns. Its glob is
  `*/eval/*.json`, so the sample folders `eval/<checkpoint>/` are not read.
- `budget_curve.py` reads `<run>/eval/<checkpoint>/*.jsonl.gz` through
  `utils/samples.py`. Rule at cap C: a sample is unchanged if `finished` and
  `tokens <= C`, otherwise unfinished and wrong. Caps above the sampled budget
  are skipped.
- `timing.py` reads the last line of `timing_*/train_log.jsonl` and the run's
  `config.yaml`, both written by `training/train.py`.

## Hard-coded plan numbers

- `OOD_PROBLEMS = {"aime24": 30, "amc23": 40}` are the benchmark sizes.
- `PLAN_TRAINING_RUNS` and `PLAN_EVALUATIONS` match Experiments 1 and 2 as
  scripted in `scripts/run_plan.sh`. Update them when the plan changes.
