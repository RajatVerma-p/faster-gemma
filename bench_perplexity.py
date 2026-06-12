# SPDX-License-Identifier: GPL-3.0-or-later
#
# Copyright (C) 2026 Rajat Verma
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Perplexity eval for the async-expert modes (the rigorous F2 quality check).

The `pipeline` mode (one-layer-behind cold experts) reaches 1.18x decode but only
~73% teacher-forced ARGMAX parity. Argmax agreement is brittle —
a near-tie flip counts as a full miss — so it cannot tell us whether the
one-layer-stale approximation actually degrades language-modeling quality. This
measures PERPLEXITY instead: exp(mean NLL) of a held-out natural-text passage,
teacher-forced through the DECODE path (single-token StaticCache steps, where the
pipeline approximation is active).

For each mode we feed the SAME true tokens, so the comparison is apples-to-apples:
  - off      exact reference perplexity
  - overlap  same-layer exact overlap — must match off (sanity check)
  - pipeline one-layer-behind — the number that decides if it's shippable

A small PPL gap (say <2-3%) means the approximation is benign despite the argmax
divergence; a large gap means it genuinely hurts and pipeline stays disabled.

Run:
  PYTORCH_ALLOC_CONF=expandable_segments:True \
    ~/.venv/bin/python3 bench_perplexity.py --compile --modes off,overlap,pipeline
"""

import argparse
import math

import torch
import torch.nn.functional as F

from config import OffloadConfig
from model_loader import resolve_arch_config, load_tokenizer
from offloaded_model import OffloadedGemmaModel


# Held-out natural-text passage (public-domain, varied register). NOT the warmup
# prompt — we want generalization, not the text the hot set was profiled on.
HELDOUT = (
    "The history of science is the study of the development of science, including "
    "both the natural and social sciences. Science is a body of empirical, theoretical, "
    "and practical knowledge about the natural world, produced by researchers making use "
    "of scientific methods, which emphasize the observation, explanation, and prediction "
    "of real-world phenomena by experiment. Given the dual status of science as objective "
    "knowledge and as a human construct, good historiography of science draws on the "
    "historical methods of both intellectual history and social history. Tracing the exact "
    "origins of modern science is possible through the many important texts which have "
    "survived from the classical world. However, the word scientist is relatively recent, "
    "first coined by the polymath William Whewell in the nineteenth century. Before that, "
    "people investigating nature called themselves natural philosophers. While empirical "
    "investigations of the natural world have been described since antiquity, and the "
    "scientific method has been employed since the Middle Ages, the dawn of modern science "
    "is often traced back to the early modern period, during what is known as the Scientific "
    "Revolution that took place in sixteenth and seventeenth century Europe."
)


@torch.inference_mode()
def decode_path_perplexity(model, prefix_len=8):
    """Perplexity of HELDOUT, teacher-forced through the single-token decode path.

    Prefill the first `prefix_len` tokens to establish context, then for every
    subsequent position run a single-token forward (decode regime), score the
    true next token, and advance with the TRUE token. PPL = exp(mean NLL) over the
    scored positions. All scored steps are single-token => pipeline mode active.
    """
    from transformers import StaticCache
    tok = model._ppl_tokenizer
    ids = tok(HELDOUT, return_tensors="pt")["input_ids"].to(model.device)
    L = ids.shape[1]
    text_cfg = model.model.config.get_text_config()
    cache = StaticCache(config=text_cfg, max_cache_len=L + 1)
    model.reset_expert_caches()

    # Prefill prefix.
    pos = torch.arange(prefix_len, device=model.device)
    o = model.model(input_ids=ids[:, :prefix_len], use_cache=True,
                    past_key_values=cache, cache_position=pos, logits_to_keep=1)
    # logits for token at prefix_len-1 predict token prefix_len.
    nll_sum = 0.0
    n = 0
    last_logits = o.logits[:, -1, :]
    cur_pos = prefix_len
    for t in range(prefix_len, L):
        true_id = ids[0, t]
        logp = F.log_softmax(last_logits.float(), dim=-1)[0, true_id]
        nll_sum += -logp.item()
        n += 1
        # Advance one decode step with the TRUE token to get the next logits.
        cur = ids[:, t:t + 1]
        cp = torch.tensor([cur_pos], device=model.device)
        o = model.model(input_ids=cur, use_cache=True, past_key_values=cache,
                        cache_position=cp, logits_to_keep=1)
        last_logits = o.logits[:, -1, :]
        cur_pos += 1
    return math.exp(nll_sum / n), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--hot", type=int, default=12)
    ap.add_argument("--modes", default="off,overlap,pipeline")
    args = ap.parse_args()

    device = "cuda:0"
    arch = resolve_arch_config(args.model)
    tokenizer = load_tokenizer(args.model)

    config = OffloadConfig(model_name=args.model, device=device,
                           compile_model=args.compile,
                           gpu_hot_experts_per_layer=args.hot,
                           async_experts="off")
    print(f"Loading model once (compile={args.compile})...")
    model = OffloadedGemmaModel.from_pretrained(arch, config, device, torch.float16)
    model.warmup(tokenizer)
    model._ppl_tokenizer = tokenizer

    modes = args.modes.split(",")
    results = {}
    for mode in modes:
        model.stop_cold_worker()
        model.config.async_experts = mode
        if mode != "off":
            model.start_cold_worker()
        if args.compile:
            decode_path_perplexity(model)  # warm compiled graphs
        ppl, n = decode_path_perplexity(model)
        print(f"  {mode:9s}: perplexity {ppl:.4f}  ({n} scored positions)")
        results[mode] = ppl
    model.stop_cold_worker()

    ref = results["off"]
    print(f"\n=== perplexity vs off ({ref:.4f}) ===")
    for mode in modes:
        if mode == "off":
            continue
        ppl = results[mode]
        print(f"  {mode:9s}: {ppl:.4f}  ({(ppl/ref - 1)*100:+.2f}%)")


if __name__ == "__main__":
    main()
