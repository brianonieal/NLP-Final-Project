# scoring

Text-only metrics on model responses. Imports only `utils`. No torch.

| File | Contents |
| --- | --- |
| `scoring.py` | `is_correct`, `answers_match`, `extract_boxed`, `normalize_answer`, `strip_thinking`, `EPISTEMIC_MARKERS`, `epistemic_token_count` |

## Answer checking

Follows Kim et al. (2026) / verl: take the last `\boxed{...}`, then try in order:
1. exact match after normalization
2. numeric comparison
3. `math_verify` (an optional import; it falls back to `False`)

- `is_correct` searches only the text after the last `</think>`.
- A response with no complete box is wrong.
- With `<think>` but no `</think>`: wrong if the token limit cut it off; if the model ended
  it itself (`finished=True`), its last box counts. Callers pass `rollout.finished`.
- `answers_match` must never raise. Malformed answers return `False`.
- Training and evaluation take `score_fn` as an argument, so tests can pass a stand-in.

## Epistemic tokens

- The 10 markers are exactly Kim et al.'s set: wait, hmm, perhaps, maybe,
  actually, alternatively, seems, might, likely, check. Don't change them, or
  results stop being comparable to the paper.
- Matching is case-insensitive and whole-word. Counts include the thinking block.
