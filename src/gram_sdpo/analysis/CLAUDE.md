# analysis

Post-run tools that read files from run folders. Imports only `config` and
`utils`. No torch, so it runs on a laptop.

| File | Contents |
| --- | --- |
| `report.py` | `collect_rows`, `to_markdown`, `write_report`, `main`: every `<runs>/*/eval/*.json` → `results.csv` + `results.md` |
| `timing.py` | `read_timing_run`, `project_hours`, `plan_hours`, `format_summary`, `main` |

Run them with:
- `python -m gram_sdpo.analysis.report --runs runs`
- `python -m gram_sdpo.analysis.timing --runs runs --plan configs/sdpo.yaml`

## Coupling (by file format, not imports)

- `report.py` reads the eval JSON written by `evaluation/evaluate.py`.
  `BASE_COLUMNS` and `BENCHMARK_METRICS` choose the columns.
- `timing.py` reads the last line of `timing_*/train_log.jsonl` and the run's
  `config.yaml`, both written by `training/train.py`. `format_summary` reads the
  solution metrics (`solutions_from_self`, `solutions_from_group`,
  `mean_solution_tokens`, `max_teacher_input_tokens`) and
  `questions_without_solution` with `.get()` defaults, so older logs still print.

## Hard-coded plan numbers

- `OOD_PROBLEMS = {"aime24": 30, "amc23": 40}` are the benchmark sizes.
- `PLAN_TRAINING_RUNS` and `PLAN_EVALUATIONS` match Experiments 1 and 2 as
  scripted in `scripts/run_plan.sh`. Update them when the plan changes.
