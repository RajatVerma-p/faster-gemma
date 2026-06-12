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

"""
Benchmark an Ollama-served model for head-to-head comparison with our
RAM->GPU expert-streaming engine (benchmark.py).

Ollama's /api/generate returns precise server-side timing fields:
  - prompt_eval_count / prompt_eval_duration  -> prefill
  - eval_count / eval_duration                -> decode
Durations are in nanoseconds.

Usage:
  python3 benchmark_ollama.py --model hf.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf
"""

import argparse
import json
import time
import urllib.request


def generate(host, model, prompt, num_predict, options=None):
    """Call Ollama /api/generate (non-streaming) and return the full JSON."""
    body = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": num_predict, "temperature": 0.0, **(options or {})},
    }
    req = urllib.request.Request(
        f"{host}/api/generate",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as resp:
        data = json.loads(resp.read())
    wall = time.perf_counter() - t0
    data["_wall_s"] = wall
    return data


def summarize(data):
    ns = 1e9
    prompt_tokens = data.get("prompt_eval_count", 0)
    prompt_dur = data.get("prompt_eval_duration", 0) / ns
    gen_tokens = data.get("eval_count", 0)
    gen_dur = data.get("eval_duration", 0) / ns
    load_dur = data.get("load_duration", 0) / ns
    return {
        "prompt_tokens": prompt_tokens,
        "generated_tokens": gen_tokens,
        "prefill_tok_s": prompt_tokens / prompt_dur if prompt_dur else 0,
        "decode_tok_s": gen_tokens / gen_dur if gen_dur else 0,
        "prefill_ms": prompt_dur * 1000,
        "decode_ms": gen_dur * 1000,
        "load_ms": load_dur * 1000,
        "wall_s": data.get("_wall_s", 0),
        "sample": (data.get("response", "") or "")[:80],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--max-tokens", type=int, default=64)
    args = ap.parse_args()

    prompts = [
        "What is the meaning of life?",
        "Write a Python function to sort a list using quicksort.",
    ]

    print(f"Model: {args.model}")
    print(f"Host: {args.host}")
    print()
    print("=== Generation Performance (Ollama) ===")

    # Warm up once (triggers load) so load time doesn't pollute the first prompt.
    print("  Warming up (loading model)...")
    warm = generate(args.host, args.model, "hi", 1)
    print(f"  Load time: {summarize(warm)['load_ms']:.0f} ms")
    print()

    for i, prompt in enumerate(prompts):
        data = generate(args.host, args.model, prompt, args.max_tokens)
        s = summarize(data)
        print(f"  Prompt {i+1} ({s['prompt_tokens']} tokens):")
        print(f"    Prefill: {s['prefill_tok_s']:.1f} tok/s ({s['prefill_ms']:.0f} ms)")
        print(f"    Decode:  {s['decode_tok_s']:.1f} tok/s, {s['generated_tokens']} tokens "
              f"({s['decode_ms']:.0f} ms)")
        print(f"    Sample: {s['sample']!r}")


if __name__ == "__main__":
    main()
