# utils

Helpers every other subpackage may import. Must not import anything else from
`gram_sdpo`.

| File | Contents |
| --- | --- |
| `logging_utils.py` | `get_logger`, `configure_logging`, `PACKAGE_LOGGER_NAME`, `LOG_FORMAT`, `DATE_FORMAT` |
| `samples.py` | Saved evaluation samples: `LEGACY_MAX_NEW_TOKENS`, `samples_file`, `write_samples`, `read_samples`, `sample_metrics`, `is_complete`. Written by `evaluation/evaluate.py`, read by `analysis/budget_curve.py`. No torch. |

## Rules

- `get_logger(name)` nests every logger under `gram_sdpo`, so one
  `configure_logging()` call controls all output. Modules call
  `get_logger(__name__)` and never add handlers themselves.
- `configure_logging()` replaces earlier handlers, so calling it twice never
  duplicates lines. Only command-line `main()` functions call it.
- Put a helper here only when two or more subpackages need it.
