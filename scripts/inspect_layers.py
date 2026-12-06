# GenAI disclosure: Claude (Anthropic) generated this file. Not yet reviewed by a person.
"""Compare raw and input_norm hidden states of the base model at a few layers.

For each layer and each ``loss.gram_norm`` mode it prints: the largest
activations and their channels, the mean and spread of the Gram matrix's
off-diagonal values, and how many tokens are nearly one-hot after L2
normalization. Runs on one T4 with Hugging Face only (no vLLM), about 7 GB:

    python scripts/inspect_layers.py --config configs/sdpo.yaml \
        --probe-file runs/probes_think.json --probes 8 --layers 3 7 14 21 27 28 \
        --override model.enable_thinking=true

``bash scripts/run_plan.sh inspect`` runs it with the probes of the current
thinking mode.
"""

import argparse
import json

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from gram_sdpo.config import load_config
from gram_sdpo.data.data import student_messages
from gram_sdpo.objectives.losses import gram_matrix, sample_token_indices
from gram_sdpo.objectives.sdpo import encode_prompt, forward_response


def main() -> None:
    """Load the model and probes, measure each layer, and print the table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/sdpo.yaml")
    parser.add_argument("--probe-file", help="Default: eval.probe_file from the config.")
    parser.add_argument("--probes", type=int, default=4, help="How many probes to use.")
    parser.add_argument("--layers", type=int, nargs="+", default=[7, 14, 21])
    parser.add_argument("--one-hot", type=float, default=0.9, help="Max |x| of a unit token.")
    parser.add_argument(
        "--override", nargs="*", default=[], metavar="SECTION.KEY=VALUE", help="Change settings."
    )
    args = parser.parse_args()
    config = load_config(args.config, args.override)
    saved = json.loads(open(args.probe_file or config.eval.probe_file, encoding="utf-8").read())
    probes = saved["probes"][: args.probes]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(config.model.name)
    # float32: the raw residual stream has very large activations, and a T4 has no fast bf16.
    model = AutoModelForCausalLM.from_pretrained(config.model.name, dtype=torch.float32)
    model = model.to(device).eval()
    print(f"{config.model.name}, {len(probes)} probes, {model.config.num_hidden_layers} layers")
    header = f"{'layer':>5} {'mode':>10} {'top |act| (channel)':>44} {'offdiag':>8} {'spread':>7}"
    print(header + f" {'one-hot':>12}")
    for layer in args.layers:
        for norm in ("none", "input_norm"):
            peak = None
            means, stds, one_hot, total = [], [], 0, 0
            for probe in probes:
                response = probe["response_ids"][: config.loss.train_max_tokens]
                prompt = encode_prompt(
                    tokenizer, student_messages(probe["question"]), config.model.enable_thinking
                )
                with torch.no_grad():
                    _, (h,) = forward_response(model, prompt, response, [layer], norm)
                h = h.float()
                channel_peak = h.abs().amax(dim=0)
                peak = channel_peak if peak is None else torch.maximum(peak, channel_peak)
                index = sample_token_indices(
                    len(response), config.loss.gram_tokens, torch.Generator().manual_seed(0)
                )
                gram = gram_matrix(h[index.to(h.device)])
                off = gram[~torch.eye(len(gram), dtype=torch.bool, device=gram.device)]
                means.append(off.mean().item())
                stds.append(off.std().item())
                one_hot += int((F.normalize(h, dim=-1).abs().amax(dim=-1) >= args.one_hot).sum())
                total += len(h)
            values, channels = peak.topk(3)
            pairs = zip(values.tolist(), channels.tolist(), strict=True)
            top = " ".join(f"{v:9.4g} ({c:4d})" for v, c in pairs)
            mean, spread = sum(means) / len(means), sum(stds) / len(stds)
            row = f"{layer:>5} {norm:>10} {top:>44} {mean:8.3f} {spread:7.3f}"
            print(row + f" {one_hot:>6}/{total:<5}")


if __name__ == "__main__":
    main()
