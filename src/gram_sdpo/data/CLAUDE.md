# data

Datasets and prompts. Imports only `utils`.

| File | Contents |
| --- | --- |
| `data.py` | `Problem`, `HUB_SOURCES`, `load_problems`, `toy_problems`, `split_train_heldout`, `student_messages`, `teacher_messages`, `render_prompt` |

## Datasets

- `dapo-math-17k`: training, plus the in-domain held-out split.
- `aime24`, `amc23`: out-of-distribution tests.
- `toy`: addition problems for tests and smoke runs. No download.

Files come from the Hugging Face Hub on first use, and nothing is stored in the
repo. The DAPO Hub file repeats each question many times, and
`problems_from_dapo_rows` keeps one copy of each. DAPO's "Answer: $Answer"
wrapper is stripped and replaced with `ANSWER_INSTRUCTION` (`\boxed{}`), as
Kim et al. (2026) did.

## Invariants

- `split_train_heldout` depends only on `heldout_size` and `seed`. Training and
  evaluation both call it, and they must agree on the held-out set. Don't change
  how it shuffles.
- The prompt text follows the student and self-teacher templates of Kim et al. /
  Hübotter et al. Changing it changes the experiment.
- `render_prompt` passes `enable_thinking` to the chat template, which switches
  Qwen3's thinking mode.
- The folder is named `data`. `.gitignore` uses `/data/` (top level only) so this
  folder stays tracked. Keep it that way.
