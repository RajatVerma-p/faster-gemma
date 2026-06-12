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

"""Validate v0.4 Change 2 (async cold-expert worker) on the real model.

Loads the 26B model ONCE and, for each async_experts mode, runs a fixed greedy
decode, recording the generated token ids and tok/s. Compares against the
inline ("off") reference:

  - "sync"     MUST be bit-exact (same token ids) — it only moves the matmul to
               another process, no numerical change.
  - "pipeline" is the one-layer-behind approximation: report token-id agreement
               and the first divergence, plus tok/s.

Run:
  PYTORCH_ALLOC_CONF=expandable_segments:True \
    ~/.venv/bin/python3 bench_async_experts.py [--compile] [--max-tokens N]
"""

import argparse
import time

import torch

from config import OffloadConfig
from model_loader import resolve_arch_config, load_tokenizer
from offloaded_model import OffloadedGemmaModel


PROMPT = "Write a short essay about the history of computing."


def greedy_decode(model, tokenizer, max_tokens):
    """Greedy decode via a StaticCache loop; returns (token_ids, tok/s)."""
    from transformers import StaticCache
    msgs = [{"role": "user", "content": PROMPT}]
    ids = tokenizer.apply_chat_template(
        msgs, add_generation_prompt=True, return_tensors="pt",
        return_dict=True)["input_ids"].to(model.device)
    prompt_len = ids.shape[1]
    text_cfg = model.model.config.get_text_config()
    cache = StaticCache(config=text_cfg, max_cache_len=prompt_len + max_tokens + 1)
    model.reset_expert_caches()

    out_ids = []
    with torch.inference_mode():
        pos = torch.arange(prompt_len, device=model.device)
        o = model.model(input_ids=ids, use_cache=True, past_key_values=cache,
                        cache_position=pos, logits_to_keep=1)
        cur = o.logits[:, -1, :].argmax(-1, keepdim=True)
        out_ids.append(cur.item())
        cur_pos = prompt_len
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(max_tokens - 1):
            cp = torch.tensor([cur_pos], device=model.device)
            o = model.model(input_ids=cur, use_cache=True, past_key_values=cache,
                            cache_position=cp, logits_to_keep=1)
            cur = o.logits[:, -1, :].argmax(-1, keepdim=True)
            out_ids.append(cur.item())
            cur_pos += 1
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    return out_ids, (max_tokens - 1) / dt


def teacher_forced_preds(model, tokenizer, ref_ids):
    """Feed a FIXED token sequence (ref prompt + ref_ids) through the model one
    token at a time and return the argmax prediction at each generated position.

    Decouples the approximation from greedy cascade: every mode sees the same
    inputs, so per-position disagreement measures the pipeline's true error, not
    a divergence that snowballs once one token flips.
    """
    from transformers import StaticCache
    msgs = [{"role": "user", "content": PROMPT}]
    ids = tokenizer.apply_chat_template(
        msgs, add_generation_prompt=True, return_tensors="pt",
        return_dict=True)["input_ids"].to(model.device)
    prompt_len = ids.shape[1]
    text_cfg = model.model.config.get_text_config()
    cache = StaticCache(config=text_cfg, max_cache_len=prompt_len + len(ref_ids) + 1)
    model.reset_expert_caches()

    preds = []
    with torch.inference_mode():
        pos = torch.arange(prompt_len, device=model.device)
        o = model.model(input_ids=ids, use_cache=True, past_key_values=cache,
                        cache_position=pos, logits_to_keep=1)
        preds.append(o.logits[:, -1, :].argmax(-1).item())
        cur_pos = prompt_len
        for tid in ref_ids[:-1]:
            cur = torch.tensor([[tid]], device=model.device)
            cp = torch.tensor([cur_pos], device=model.device)
            o = model.model(input_ids=cur, use_cache=True, past_key_values=cache,
                            cache_position=cp, logits_to_keep=1)
            preds.append(o.logits[:, -1, :].argmax(-1).item())
            cur_pos += 1
    return preds


def first_divergence(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return -1 if len(a) == len(b) else min(len(a), len(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--hot", type=int, default=12)
    ap.add_argument("--modes", default="off,sync",
                    help="comma list of async_experts modes to compare vs off")
    ap.add_argument("--fused", action="store_true",
                    help="enable the fused grouped int8 GEMV for GPU hot experts (Change 3a)")
    args = ap.parse_args()

    arch = resolve_arch_config(args.model)
    tokenizer = load_tokenizer(args.model)
    device = "cuda:0"

    modes = args.modes.split(",")
    # Load the model ONCE (in "off"), then switch async modes in place — same
    # weights on GPU, no double load, and a stronger parity test (the sync path
    # reads the very tensors the off path used). The worker holds shared-memory
    # views of those same cold weights.
    config = OffloadConfig(model_name=args.model, device=device,
                           compile_model=args.compile,
                           gpu_hot_experts_per_layer=args.hot,
                           async_experts="off",
                           fused_hot_experts=args.fused)
    print(f"Loading model once (compile={args.compile}, fused={args.fused})...")
    model = OffloadedGemmaModel.from_pretrained(arch, config, device, torch.float16)
    model.warmup(tokenizer)

    # First establish the reference token sequence from a clean "off" decode with
    # the UNFUSED hot path, for teacher-forced parity (every mode then predicts on
    # these fixed inputs). Toggling fused off here means --fused runs get a true
    # parity signal (fused vs unfused), not fused-vs-fused.
    def set_fused(on):
        for m in model.model.modules():
            if hasattr(m, "_fused_hot"):
                m._fused_hot = on
    model.config.async_experts = "off"
    model.stop_cold_worker()
    set_fused(False)
    if args.compile:
        greedy_decode(model, tokenizer, args.max_tokens)  # warm compiled graphs
    ref_ids, _ = greedy_decode(model, tokenizer, args.max_tokens)
    set_fused(args.fused)

    results = {}
    for mode in modes:
        model.stop_cold_worker()  # clean slate; re-tags modes correctly
        model.config.async_experts = mode
        if mode != "off":
            model.start_cold_worker()
        # Throwaway decode: warms compiled graphs (and the worker) so the timed
        # run measures steady state, not one-time compilation.
        greedy_decode(model, tokenizer, args.max_tokens)
        print(f"\n=== mode={mode} (compile={args.compile}) ===")
        t0 = time.time()
        ids, tps = greedy_decode(model, tokenizer, args.max_tokens)
        print(f"  decode {tps:.2f} tok/s, {len(ids)} tok, total {time.time()-t0:.0f}s")
        print(f"  text: {tokenizer.decode(ids)[:160]!r}")
        preds = teacher_forced_preds(model, tokenizer, ref_ids)
        results[mode] = (ids, tps, preds)
    model.stop_cold_worker()

    # Teacher-forced reference: off-mode predictions on the off-mode sequence.
    ref_preds = results["off"][2]
    _, ref_tps, _ = results["off"]
    print(f"\n=== parity vs off (ref {ref_tps:.2f} tok/s) ===")
    for mode in modes:
        if mode == "off":
            continue
        ids, tps, preds = results[mode]
        div = first_divergence(ref_ids, ids)
        gmatch = "BIT-EXACT" if div == -1 else f"diverges@{div}/{len(ref_ids)}"
        # Teacher-forced per-position argmax agreement (decoupled from cascade).
        agree = sum(1 for a, b in zip(ref_preds, preds) if a == b)
        tf = f"{agree}/{len(ref_preds)} argmax match ({100*agree/len(ref_preds):.0f}%)"
        print(f"  {mode}: {tps:.2f} tok/s ({tps/ref_tps:.2f}x)")
        print(f"      greedy: {gmatch}; teacher-forced: {tf}")


if __name__ == "__main__":
    main()
