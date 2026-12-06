# modeling

Loading the model and sampling from it. Imports only `config` and `utils`.

| File | Contents |
| --- | --- |
| `modeling.py` | `load_student`, `attach_lora`, `enable_gradient_checkpointing`, `load_adapter_weights`, `base_model`, `decoder_layers`, `prepare_tokenizer`, `resolve_dtype`, `pick_device`, `release_gpu_cache` |
| `rollout.py` | `Rollout`, `sample_responses`, `end_token_ids`, `trim_at_end_token` |
| `vllm_engine.py` | `VllmSampler`, `make_sampler`, `rollouts_from_output`, `vllm_lora_rank`, `default_max_model_len` |

## Key idea: one set of weights, three roles

The student is the base model plus LoRA adapters. Inside `with base_model(model):`
the adapters are off, so the same weights act as π0:
- the self-teacher (fed `x, s, y`)
- the Gram anchor and KL target (fed `x, y`)

Don't load a second model copy for training. The one exception is vLLM
(`inference.engine: vllm`), which keeps its own frozen base copy for sampling
only and receives the current adapter through `VllmSampler.use_student`
before each call.

## Invariants

- `base_model()` turns adapters off, sets `eval()` (no dropout), wraps the block in
  `torch.no_grad()`, and restores the previous train/eval mode on exit.
- A freshly attached adapter is a no-op: before training, the student's outputs
  equal π0's. Tests rely on this.
- The tokenizer pads on the left (decoder-only batched generation).
- `sample_responses` halves its batch size and retries on CUDA OOM. It raises
  only at batch size 1. It restores the model's training mode afterwards.
- A `Rollout` keeps the end-of-turn token. `finished=False` means the token limit
  cut the response off.
- `model.gradient_checkpointing: true` checkpoints only in training mode with
  gradients on, so sampling (eval mode) and the `base_model()` passes are unaffected,
  and `generate()` keeps its KV cache. Loss and gradients match the flag off.
- `transformers` and `peft` are imported inside functions.
- Call `release_gpu_cache()` after sampling and before the training forward passes.
