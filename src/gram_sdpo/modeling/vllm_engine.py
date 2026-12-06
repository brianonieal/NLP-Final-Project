# GenAI disclosure: Claude (Anthropic) generated this file for Rajiv Khandpur.
"""Sampling with vLLM, sharing one GPU with the Hugging Face student.

The student is trained with Hugging Face and PEFT as before. vLLM holds its
own copy of the frozen base model and only samples. Before each sampling call
the current LoRA adapter is saved to disk and handed to vLLM under a new id,
so vLLM samples from the student as it stands. With the adapter cleared, vLLM
samples from the base model.

vLLM and the training code share the GPU. ``inference.gpu_memory_utilization``
is vLLM's share. With ``inference.sleep_between_calls`` on, vLLM moves its
weights to CPU memory and frees its KV cache after each call, so the training
passes get the whole card back between calls.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import torch

from gram_sdpo.config import Config
from gram_sdpo.modeling.rollout import Rollout, trim_at_end_token
from gram_sdpo.utils.logging_utils import get_logger

logger = get_logger(__name__)

# vLLM accepts only these maximum LoRA ranks.
_VLLM_LORA_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)
# Room for the student prompt on top of the longest response.
_PROMPT_ROOM = 2048


def vllm_lora_rank(rank: int) -> int:
    """Return the smallest rank vLLM accepts that fits a LoRA of ``rank``."""
    for allowed in _VLLM_LORA_RANKS:
        if allowed >= rank:
            return allowed
    raise ValueError(f"LoRA rank {rank} is larger than vLLM supports")


def default_max_model_len(config: Config) -> int:
    """Longest prompt plus response vLLM must hold, from the config's limits."""
    longest = max(config.rollout.max_new_tokens, config.eval.max_new_tokens)
    return longest + _PROMPT_ROOM


def vllm_top_k(top_k: int) -> int:
    """Translate this package's top-k setting, where zero or less turns it off."""
    return top_k if top_k > 0 else 0


class VllmSampler:
    """A vLLM engine that samples from the base model or the current adapter.

    Args:
        config: The run configuration.
        llm_factory: Builds the engine from keyword arguments. Tests pass a
            stand-in. By default ``vllm.LLM`` is used.
    """

    def __init__(self, config: Config, llm_factory: Any | None = None) -> None:
        """Start the vLLM engine on the GPU."""
        self.config = config
        self.sleeping = False
        self._adapter: Any | None = None
        self._adapter_id = 0
        settings = config.inference
        max_model_len = settings.max_model_len or default_max_model_len(config)
        if llm_factory is None:
            from vllm import LLM

            llm_factory = LLM
        logger.info(
            "Starting vLLM for %s: %.0f%% of GPU memory, up to %d tokens per sequence",
            config.model.name,
            100 * settings.gpu_memory_utilization,
            max_model_len,
        )
        self.llm = llm_factory(
            model=config.model.name,
            dtype="bfloat16",
            seed=config.train.seed,
            gpu_memory_utilization=settings.gpu_memory_utilization,
            max_model_len=max_model_len,
            enable_lora=True,
            max_loras=1,
            max_lora_rank=vllm_lora_rank(config.model.lora_r),
            enable_sleep_mode=settings.sleep_between_calls,
            enforce_eager=settings.enforce_eager,
        )
        if settings.sleep_between_calls:
            self.sleep()

    def use_adapter(self, adapter_dir: str | Path | None) -> None:
        """Sample from a saved LoRA adapter, or from the base model with ``None``.

        Every call gets a new adapter id, so vLLM reloads the weights even when
        the folder is the same one rewritten after a training step.

        Args:
            adapter_dir: A folder written by ``model.save_pretrained``.
        """
        if adapter_dir is None:
            self._adapter = None
            return
        from vllm.lora.request import LoRARequest

        self._adapter_id += 1
        self._adapter = LoRARequest(
            lora_name=f"student-{self._adapter_id}",
            lora_int_id=self._adapter_id,
            lora_path=str(Path(adapter_dir).resolve()),
        )

    def use_student(self, model: Any, folder: str | Path) -> None:
        """Save the student's current adapter to ``folder`` and sample from it.

        Args:
            model: The PEFT student.
            folder: Where the adapter is written. It is replaced each call.
        """
        folder = Path(folder)
        if folder.exists():
            shutil.rmtree(folder)
        model.save_pretrained(str(folder))
        self.use_adapter(folder)

    def sleep(self) -> None:
        """Free vLLM's GPU memory until the next sampling call."""
        if not self.sleeping:
            self.llm.sleep(level=1)
            self.sleeping = True

    def wake(self) -> None:
        """Take GPU memory back for sampling."""
        if self.sleeping:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.llm.wake_up()
            self.sleeping = False

    def sample(
        self,
        tokenizer: Any,
        prompts: list[str],
        n_per_prompt: int,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        end_ids: set[int],
    ) -> list[list[Rollout]]:
        """Sample ``n_per_prompt`` responses for each prompt.

        The prompts are tokenized here with the student's tokenizer, so vLLM
        sees exactly the tokens the training passes see.

        Args:
            tokenizer: The student's tokenizer.
            prompts: Prompt texts that already include the chat template.
            n_per_prompt: Responses per prompt.
            max_new_tokens: Token limit for each response.
            temperature: Sampling temperature. Zero means greedy decoding.
            top_p: Nucleus sampling threshold.
            top_k: Top-k cutoff. Zero or less turns it off.
            end_ids: Token ids that end a response.

        Returns:
            One list of rollouts per prompt, in the order given.
        """
        from vllm import SamplingParams, TokensPrompt

        params = SamplingParams(
            n=n_per_prompt,
            max_tokens=max_new_tokens,
            temperature=max(temperature, 0.0),
            top_p=top_p,
            top_k=vllm_top_k(top_k),
            stop_token_ids=sorted(end_ids),
        )
        inputs = [
            TokensPrompt(prompt_token_ids=tokenizer(p, add_special_tokens=False).input_ids)
            for p in prompts
        ]
        self.wake()
        try:
            outputs = self.llm.generate(inputs, params, lora_request=self._adapter, use_tqdm=False)
        finally:
            if self.config.inference.sleep_between_calls:
                self.sleep()
        return [rollouts_from_output(output, tokenizer, end_ids) for output in outputs]


def rollouts_from_output(output: Any, tokenizer: Any, end_ids: set[int]) -> list[Rollout]:
    """Turn one vLLM ``RequestOutput`` into rollouts.

    vLLM keeps the end token in ``token_ids``, as Hugging Face sampling does
    after trimming, so both engines hand the training code the same layout.

    Args:
        output: A ``RequestOutput`` with one completion per sample.
        tokenizer: Used to decode the tokens.
        end_ids: Token ids that end a response.

    Returns:
        One rollout per completion.
    """
    rollouts = []
    for completion in output.outputs:
        token_ids, found_end = trim_at_end_token(list(completion.token_ids), end_ids)
        finished = found_end or completion.finish_reason == "stop"
        text = tokenizer.decode(token_ids, skip_special_tokens=True)
        rollouts.append(Rollout(text=text, token_ids=token_ids, finished=finished))
    return rollouts


def make_sampler(config: Config) -> VllmSampler | None:
    """Start a vLLM sampler when the config asks for one, otherwise return ``None``."""
    if config.inference.engine != "vllm":
        return None
    # vLLM starts its engine in a child process. "spawn" keeps that process
    # from inheriting this process's CUDA state.
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    return VllmSampler(config)
