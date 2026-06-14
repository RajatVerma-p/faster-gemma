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

"""Run the num_cpu_moe auto-tuner across multiple MoE models x context lengths.

Produces a matrix showing, per (model, context): the OOM cliff, the recommended
num_cpu_moe, peak VRAM, and measured prefill/decode tok/s — and how the cliff
rises with context (KV cache crowds out GPU-resident experts).

Usage:
  autotune_matrix.py --models qwen3:30b-a3b deepseek-v2-lite mixtral:8x7b \
                     --contexts 4096 8192 16384 32768
"""
import argparse, json, sys
import autotune_ncmoe as at


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--contexts", nargs="+", type=int,
                    default=[4096, 8192, 16384, 32768])
    ap.add_argument("--margin", type=int, default=1)
    args = ap.parse_args()

    rows = []
    for model in args.models:
        try:
            gguf = at.resolve_gguf(model)
            layers = at.gguf_block_count(gguf)
        except SystemExit as e:
            print(f"[skip] {model}: {e}", flush=True)
            continue
        print(f"\n{'#'*64}\n# {model}  (layers={layers}, gguf={gguf.split('/')[-1][:24]}...)\n{'#'*64}",
              flush=True)
        for ctx in args.contexts:
            print(f"\n----- {model} @ ctx {ctx} -----", flush=True)
            try:
                n_opt, cache = at.tune(gguf, ctx, layers, args.margin, verbose=True)
            except SystemExit as e:
                print(f"  [infeasible] {e}", flush=True)
                rows.append({"model": model, "layers": layers, "ctx": ctx,
                             "cliff": None, "n_opt": None, "vram": None,
                             "prefill": None, "decode": None})
                continue
            cliff = min((n for n, r in cache.items() if r["feasible"]), default=None)
            r = at.probe(gguf, ctx, n_opt, measure=True)
            rows.append({"model": model, "layers": layers, "ctx": ctx,
                         "cliff": cliff, "n_opt": n_opt, "vram": r["vram"],
                         "prefill": r.get("prefill_tps"), "decode": r["decode_tps"]})
            print(f"  => num_cpu_moe={n_opt}  VRAM={r['vram']}MiB  "
                  f"prefill={(r.get('prefill_tps') or 0):.1f}  "
                  f"decode={(r['decode_tps'] or 0):.2f} tok/s", flush=True)

    # summary
    print("\n\n" + "=" * 78)
    print("AUTO-TUNE MATRIX  (num_cpu_moe per model x context)")
    print("=" * 78)
    print(f"{'model':<20}{'layers':>7}{'ctx':>8}{'cliff':>7}{'n_opt':>7}"
          f"{'VRAM':>9}{'prefill':>9}{'decode':>9}")
    for r in rows:
        def f(x, d=""):
            return d if x is None else x
        print(f"{r['model']:<20}{r['layers']:>7}{r['ctx']:>8}"
              f"{f(r['cliff'],'OOM'):>7}{f(r['n_opt'],'-'):>7}"
              f"{f(r['vram'],'-'):>9}"
              f"{(f'{r['prefill']:.1f}' if r['prefill'] else '-'):>9}"
              f"{(f'{r['decode']:.2f}' if r['decode'] else '-'):>9}")
    # save json
    with open("/tmp/autotune_matrix.json", "w") as fh:
        json.dump(rows, fh, indent=2)
    print("\n(saved /tmp/autotune_matrix.json)")


if __name__ == "__main__":
    main()
