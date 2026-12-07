# GenAI disclosure: Claude (Anthropic) generated this file for Rajiv Khandpur.
"""Tests for the vLLM sampling path, with a stand-in for vLLM.

vLLM needs a GPU, so these tests replace it with a small fake that records
what it was asked to do. They check the plumbing: prompts, sampling settings,
adapter hand-offs, sleep and wake, and how outputs become rollouts.
"""

import json
import sys
import types
from dataclasses import dataclass, field

import pytest

from gram_sdpo.config import load_config
from gram_sdpo.data.data import Problem
from gram_sdpo.evaluation.evaluate import load_or_build_probes
from gram_sdpo.modeling.vllm_engine import (
    VllmSampler,
    default_max_model_len,
    rollouts_from_output,
    vllm_lora_rank,
    vllm_top_k,
)
from gram_sdpo.training.train import train

END = 1  # the tiny tokenizer's end token


@dataclass
class FakeCompletion:
    """One completion, shaped like vLLM's ``CompletionOutput``."""

    token_ids: list[int]
    finish_reason: str


@dataclass
class FakeOutput:
    """One prompt's results, shaped like vLLM's ``RequestOutput``."""

    outputs: list[FakeCompletion]


@dataclass
class FakeLLM:
    """Records every call the sampler makes to the engine."""

    kwargs: dict
    calls: list = field(default_factory=list)
    events: list = field(default_factory=list)

    def generate(self, prompts, params, lora_request=None, use_tqdm=True):
        """Return ``params.n`` short completions per prompt."""
        self.calls.append((prompts, params, lora_request))
        self.events.append("generate")
        completions = [FakeCompletion([10 + i, 11, END], "stop") for i in range(params.n - 1)]
        completions.append(FakeCompletion([12, 13, 14], "length"))
        return [FakeOutput(list(completions)) for _ in prompts]

    def sleep(self, level=1):
        """Record a sleep."""
        self.events.append(f"sleep{level}")

    def wake_up(self, tags=None):
        """Record a wake-up."""
        self.events.append("wake")


@pytest.fixture
def fake_vllm(monkeypatch):
    """Install a stand-in ``vllm`` package with the names the sampler imports."""

    @dataclass
    class SamplingParams:
        n: int = 1
        max_tokens: int = 16
        temperature: float = 1.0
        top_p: float = 1.0
        top_k: int = 0
        stop_token_ids: list = field(default_factory=list)

    @dataclass
    class LoRARequest:
        lora_name: str
        lora_int_id: int
        lora_path: str = ""

    def tokens_prompt(prompt_token_ids):
        return {"prompt_token_ids": prompt_token_ids}

    vllm = types.ModuleType("vllm")
    vllm.SamplingParams = SamplingParams
    vllm.TokensPrompt = tokens_prompt
    lora = types.ModuleType("vllm.lora")
    request = types.ModuleType("vllm.lora.request")
    request.LoRARequest = LoRARequest
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.lora", lora)
    monkeypatch.setitem(sys.modules, "vllm.lora.request", request)
    return vllm


def make_sampler(config):
    """A sampler whose engine is a ``FakeLLM``."""
    config.inference.engine = "vllm"
    return VllmSampler(config, llm_factory=lambda **kwargs: FakeLLM(kwargs))


def test_engine_settings_follow_the_config(tiny_config, fake_vllm):
    """The engine gets the model, memory share, LoRA rank, and length limit."""
    tiny_config.model.lora_r = 12
    tiny_config.inference.gpu_memory_utilization = 0.4
    sampler = make_sampler(tiny_config)
    kwargs = sampler.llm.kwargs
    assert kwargs["model"] == tiny_config.model.name
    assert kwargs["gpu_memory_utilization"] == 0.4
    assert kwargs["enable_lora"] and kwargs["max_lora_rank"] == 16
    assert kwargs["max_model_len"] == default_max_model_len(tiny_config)
    assert kwargs["enable_sleep_mode"] is True
    assert sampler.llm.events == ["sleep1"]


def test_lora_rank_and_top_k_translation():
    """Ranks round up to what vLLM accepts, and top-k zero means off."""
    assert vllm_lora_rank(16) == 16
    assert vllm_lora_rank(2) == 8
    with pytest.raises(ValueError):
        vllm_lora_rank(1000)
    assert vllm_top_k(0) == 0 and vllm_top_k(-1) == 0 and vllm_top_k(20) == 20


def test_sample_groups_outputs_and_keeps_the_end_token(tiny_config, tiny_tokenizer, fake_vllm):
    """Each prompt gets n rollouts, the end token stays, and length-capped ones are unfinished."""
    sampler = make_sampler(tiny_config)
    groups = sampler.sample(
        tiny_tokenizer, ["ab", "cd"], 3, 8, temperature=0.6, top_p=0.95, top_k=20, end_ids={END}
    )
    assert [len(g) for g in groups] == [3, 3]
    assert groups[0][0].token_ids[-1] == END and groups[0][0].finished
    assert not groups[0][-1].finished
    prompts, params, lora = sampler.llm.calls[0]
    assert (
        prompts[0]["prompt_token_ids"] == tiny_tokenizer("ab", add_special_tokens=False).input_ids
    )
    assert (params.n, params.max_tokens, params.top_k, params.stop_token_ids) == (3, 8, 20, [END])
    assert lora is None
    assert sampler.llm.events == ["sleep1", "wake", "generate", "sleep1"]


def test_rollouts_trim_anything_after_the_end_token(tiny_tokenizer):
    """Tokens after the first end token are dropped."""
    output = FakeOutput([FakeCompletion([10, END, 11], "stop")])
    (rollout,) = rollouts_from_output(output, tiny_tokenizer, {END})
    assert rollout.token_ids == [10, END] and rollout.finished


def test_each_adapter_hand_off_gets_a_new_id(tiny_config, tiny_model, fake_vllm, tmp_path):
    """Rewriting the same folder still makes vLLM reload, because the id changes."""
    sampler = make_sampler(tiny_config)
    folder = tmp_path / "adapter"
    sampler.use_student(tiny_model, folder)
    first = sampler._adapter
    sampler.use_student(tiny_model, folder)
    second = sampler._adapter
    assert (folder / "adapter_config.json").exists()
    assert first.lora_int_id != second.lora_int_id
    assert second.lora_path == str(folder.resolve())
    sampler.use_adapter(None)
    assert sampler._adapter is None


def test_training_samples_from_the_current_adapter(
    tiny_model, tiny_tokenizer, tiny_config, fake_vllm
):
    """Every step hands vLLM a fresh adapter before it samples."""
    sampler = make_sampler(tiny_config)
    problems = [Problem("p1", "What is 1 + 2?", "3"), Problem("p2", "What is 2 + 2?", "4")]
    run_dir = train(
        tiny_config,
        score_fn=lambda response, answer, finished: True,
        model=tiny_model,
        tokenizer=tiny_tokenizer,
        problems=problems,
        sampler=sampler,
    )
    ids = [call[2].lora_int_id for call in sampler.llm.calls]
    assert ids == [1, 2]
    assert (run_dir / "vllm_adapter" / "adapter_config.json").exists()
    lines = (run_dir / "train_log.jsonl").read_text().splitlines()
    assert json.loads(lines[-1])["attempts_trained"] > 0


def test_probes_are_rebuilt_when_the_thinking_mode_changes(
    tiny_model, tiny_tokenizer, tiny_config, fake_vllm
):
    """A thinking-off probe file is not reused for a thinking-on run."""
    heldout = [Problem("p1", "What is 1 + 2?", "3"), Problem("p2", "What is 2 + 2?", "4")]
    path = tiny_config.eval.probe_file
    old = {"model": tiny_config.model.name, "probes": [{"question": "q", "response_ids": [3, 4]}]}
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(old, handle)

    tiny_config.model.enable_thinking = False
    assert load_or_build_probes(tiny_model, tiny_tokenizer, tiny_config, heldout) == old["probes"]

    tiny_config.model.enable_thinking = True
    sampler = make_sampler(tiny_config)
    sampler.use_adapter("somewhere")
    probes = load_or_build_probes(tiny_model, tiny_tokenizer, tiny_config, heldout, sampler)
    assert [p["question"] for p in probes] == [p.question for p in heldout]
    assert sampler.llm.calls[0][2] is None  # probes come from the base model
    with open(path, encoding="utf-8") as handle:
        assert json.load(handle)["enable_thinking"] is True


def test_config_rejects_an_unknown_engine(tmp_path):
    """A typo in the engine name fails at load time."""
    path = tmp_path / "c.yaml"
    path.write_text("inference:\n  engine: vlm\n")
    with pytest.raises(ValueError, match="inference.engine"):
        load_config(path)
