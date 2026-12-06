# GenAI disclosure: Claude (Anthropic) generated this file. Not yet reviewed by a person.
"""Tests for ``loss.gram_norm``: which hidden-state features the Gram terms see."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gram_sdpo.config import Config, load_config
from gram_sdpo.modeling.modeling import decoder_layers
from gram_sdpo.objectives.sdpo import example_losses, forward_response, gram_distance


class Scale(nn.Module):
    """Stand-in for a decoder layer's ``input_layernorm``: multiplies by a constant."""

    def __init__(self, factor: float) -> None:
        """Store the factor as a parameter so the stub has a device."""
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(factor))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Scale the input."""
        return hidden * self.weight


class StubDecoder(nn.Module):
    """A Llama-shaped stub: ``model.layers[i].input_layernorm`` and L + 1 hidden states."""

    def __init__(self, n_layers: int) -> None:
        """Build ``n_layers`` layers whose norms multiply by 10, 20, 30, ..."""
        super().__init__()
        layers = nn.ModuleList()
        for i in range(n_layers):
            layer = nn.Module()
            layer.input_layernorm = Scale(10.0 * (i + 1))
            layers.append(layer)
        self.model = nn.Module()
        self.model.layers = layers

    def forward(self, input_ids, output_hidden_states=False, logits_to_keep=0):
        """Hidden state ``j`` is all ``j + 1``, so each state is identifiable."""
        length = input_ids.shape[1]
        states = tuple(
            torch.full((1, length, 4), float(j + 1)) for j in range(len(self.model.layers) + 1)
        )
        return SimpleNamespace(
            logits=torch.zeros(1, logits_to_keep, 5),
            hidden_states=states if output_hidden_states else None,
        )


def test_gram_norm_defaults_to_input_norm_and_rejects_unknown_values(tmp_path):
    """The default is input_norm; anything but none/input_norm fails at load time."""
    assert Config().loss.gram_norm == "input_norm"
    path = tmp_path / "c.yaml"
    path.write_text("{}", encoding="utf-8")
    assert load_config(path, ["loss.gram_norm=none"]).loss.gram_norm == "none"
    with pytest.raises(ValueError, match="gram_norm"):
        load_config(path, ["loss.gram_norm=rms"])


def test_input_norm_uses_the_receiving_layers_norm_and_skips_the_last_state():
    """State i goes through layers[i].input_layernorm, -2 through layers[-1]; -1 is untouched."""
    model = StubDecoder(n_layers=3)  # 4 hidden states
    _, hidden = forward_response(model, [1, 2], [3, 4, 5], [0, 1, -2, -1], "input_norm")
    assert [h.shape for h in hidden] == [(3, 4)] * 4
    assert torch.all(hidden[0] == 1 * 10)  # embeddings -> layers[0]
    assert torch.all(hidden[1] == 2 * 20)  # input to layer 1 -> layers[1]
    assert torch.all(hidden[2] == 3 * 30)  # hidden_states[-2] -> layers[-1] (= layers[2])
    assert torch.all(hidden[3] == 4)  # final-norm output, untouched
    _, raw = forward_response(model, [1, 2], [3, 4, 5], [0, 1, -2, -1], "none")
    assert [h[0, 0].item() for h in raw] == [1, 2, 3, 4]


def test_decoder_layers_sees_through_the_peft_wrapper(tiny_model):
    """A PEFT wrapper is unwrapped first; GPT-2 has no model.layers, so it is refused clearly."""
    stub = StubDecoder(n_layers=2)
    assert decoder_layers(stub) is stub.model.layers
    wrapped = SimpleNamespace(get_base_model=lambda: stub)
    assert decoder_layers(wrapped) is stub.model.layers
    with pytest.raises(ValueError, match="GPT2LMHeadModel"):
        decoder_layers(tiny_model)


def test_input_norm_at_a_middle_layer_of_gpt2_raises_a_clear_error(
    tiny_model, tiny_tokenizer, tiny_config
):
    """GPT-2 has no input_layernorm, so input_norm before the last state is refused."""
    with pytest.raises(ValueError, match="gram_norm=none"):
        forward_response(tiny_model, [5, 6], [7, 8, 9], [1], "input_norm")
    tiny_config.loss.gram_norm = "input_norm"
    tiny_config.loss.gram_layers = [1]
    tiny_config.loss.gram_weight = 1.0
    with pytest.raises(ValueError, match="input_layernorm"):
        example_losses(tiny_model, tiny_tokenizer, tiny_config, "q", [10, 11, 12], "abc")
    with pytest.raises(ValueError, match="input_layernorm"):
        gram_distance(tiny_model, tiny_tokenizer, tiny_config, "q", [10, 11, 12])


def test_input_norm_leaves_the_final_state_alone_even_on_gpt2(tiny_model):
    """The last hidden state is never normalized, so input_norm at -1 needs no norm module."""
    _, normed = forward_response(tiny_model, [5, 6], [7, 8, 9], [-1], "input_norm")
    _, raw = forward_response(tiny_model, [5, 6], [7, 8, 9], [-1], "none")
    assert torch.equal(normed[0], raw[0])


def test_gram_norm_none_works_at_a_middle_layer_of_gpt2(tiny_model, tiny_tokenizer, tiny_config):
    """With gram_norm=none, a middle layer gives the raw residual stream."""
    prompt, response = [5, 6], [7, 8, 9]
    _, hidden = forward_response(tiny_model, prompt, response, [1], "none")
    full = tiny_model(input_ids=torch.tensor([prompt + response]), output_hidden_states=True)
    assert torch.equal(hidden[0], full.hidden_states[1][0, len(prompt) :])
    tiny_config.loss.gram_layers = [1]
    tiny_config.loss.gram_weight = 1.0
    losses = example_losses(tiny_model, tiny_tokenizer, tiny_config, "q", [10, 11, 12], "abc")
    assert losses["gram"].item() == pytest.approx(0.0, abs=1e-6)
    assert gram_distance(
        tiny_model, tiny_tokenizer, tiny_config, "q", [10, 11, 12]
    ) == pytest.approx(0.0, abs=1e-6)
