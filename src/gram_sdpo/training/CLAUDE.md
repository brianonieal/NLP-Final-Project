# training

The SDPO training loop. Imports `config`, `data`, `modeling`, `objectives`,
`scoring`, and `utils`.

| File | Contents |
| --- | --- |
| `train.py` | `train_step`, `train`, `latest_checkpoint`, `save_checkpoint`, `TRAINER_STATE_FILE`, `ScoreFn`, `_mean`, `main` |

Run it with `python -m gram_sdpo.training.train --config configs/<file>.yaml`.

## What one step does

1. Sample `rollouts_per_question` responses for each question.
2. Score them with `score_fn`.
3. Skip questions with no correct rollout.
4. Compute `example_losses` for each remaining attempt.
5. Sum the gradients of `total / n_examples`, clip, and take one optimizer step.

The LR scheduler advances only on steps that trained on something.

## Run folder layout (other code reads this)

```
<train.output_dir>/
  config.yaml          # read by analysis/timing.py
  train_log.jsonl      # one JSON line per step, keys from train_step
  train.log
  checkpoints/step-NNNNN/   # PEFT adapter; the newest also has trainer_state.pt
```

- Only the newest checkpoint keeps `trainer_state.pt` (optimizer + scheduler),
  unless `train.keep_all_trainer_states: true`. `save_checkpoint` writes the new
  adapter and trainer state (temp file, then rename) before deleting older trainer
  states, so a crash mid-save always leaves one resumable checkpoint. Adapters are
  never deleted. On Google Drive, deleted files go to the Drive trash and still
  count toward quota until the trash is emptied.

- `analysis/timing.py` reads the metric keys in `train_log.jsonl`. Rename them in
  both places.
- Solution metrics per step (tokenization only, no extra forward passes):
  `solutions_from_self`, `solutions_from_group` (attempts given an s, by
  source), `mean_solution_tokens` (s as the teacher sees it, 0.0 if none),
  `max_teacher_input_tokens` (teacher prompt + response after
  `train_max_tokens`), `attempts_skipped_context`. They use the shared helpers in
  `objectives/sdpo.py`.
- `evaluation/evaluate.py` imports `ScoreFn` and `_mean` from here. Don't remove them.
- `tests/test_pipeline.py` monkeypatches `train` in this module to test `main()`.

## Resume

`--resume` restores the adapter, optimizer, and scheduler from the newest `step-*`
folder that has `trainer_state.pt`. RNGs are reseeded with `seed + step`, so a
resumed run is repeatable but not bit-identical to an unbroken one.
