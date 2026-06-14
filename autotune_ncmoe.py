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

"""Auto-tune Ollama's `num_cpu_moe` for a given MoE model + GPU + context length.

Finds the optimal `--n-cpu-moe N` to pass to llama-server (the value the Ollama
`num_cpu_moe` option, PR ollama/ollama#16688, forwards). Drives the *bundled*
Ollama llama-server binary directly — no modified Ollama needed.

Why this is a simple search (validated empirically in bench_ncmoe.py):
  - decode throughput rises *monotonically* as N falls (fewer CPU expert matmuls),
  - VRAM use rises *monotonically* as N falls (more expert layers resident on GPU),
  - below some N the model OOMs (often on the KV cache at the target context).
So the optimum is always "the lowest N that still fits in VRAM at this context."
That makes tuning a 1-D feasibility search for the OOM cliff (binary search,
~log2(layers) loads) plus a safety back-off, then one confirmation timing run.

IMPORTANT: the optimal N depends on context length `-c` (a larger KV cache pushes
the cliff to a higher N), so the result is per (model, GPU, context).

Usage:
  autotune_ncmoe.py --model gemma4-26b-offload --ctx 4096
  autotune_ncmoe.py --gguf /path/to/model.gguf --ctx 8192 --margin 1
"""
import argparse, glob, json, os, struct, subprocess, sys, time, urllib.request

OLLAMA_LIB = "/usr/local/lib/ollama"
CUDA_LIB = OLLAMA_LIB + "/cuda_v12"   # RTX 2070 = compute 7.5, driver 12.4
BIN = OLLAMA_LIB + "/llama-server"
MODELS_ROOT = os.path.expanduser("~/.ollama/models")
HOST = "127.0.0.1"
PORT = 38790


# ----------------------------------------------------------------------------
# Model resolution
# ----------------------------------------------------------------------------
def resolve_gguf(model_name):
    """Resolve an Ollama model name (e.g. 'gemma4-26b-offload[:tag]') to its
    on-disk GGUF blob path via the local manifest."""
    name, _, tag = model_name.partition(":")
    tag = tag or "latest"
    hits = glob.glob(f"{MODELS_ROOT}/manifests/**/{name}/{tag}", recursive=True)
    if not hits:
        sys.exit(f"could not find manifest for model '{model_name}' under {MODELS_ROOT}")
    manifest = json.load(open(hits[0]))
    for layer in manifest["layers"]:
        if layer["mediaType"].endswith(".model"):
            digest = layer["digest"].replace(":", "-")
            return f"{MODELS_ROOT}/blobs/{digest}"
    sys.exit(f"no model layer in manifest {hits[0]}")


def gguf_block_count(path):
    """Read <arch>.block_count from the GGUF header (the # of transformer layers
    = the inclusive upper bound for --n-cpu-moe)."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            sys.exit(f"{path} is not a GGUF file")
        struct.unpack("<I", f.read(4))                 # version
        struct.unpack("<Q", f.read(8))                 # n_tensors
        n_kv = struct.unpack("<Q", f.read(8))[0]
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8}

        def rstr():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def rval(vt):
            if vt == 8:
                return rstr()
            if vt == 9:  # array — return descriptor, skip payload at call site
                et = struct.unpack("<I", f.read(4))[0]
                ln = struct.unpack("<Q", f.read(8))[0]
                if et == 8:
                    for _ in range(ln):
                        rstr()
                else:
                    f.read(sizes[et] * ln)
                return None
            fmt = {0: "<b", 1: "<B", 2: "<h", 3: "<H", 4: "<I", 5: "<i",
                   6: "<f", 7: "<?", 10: "<Q", 11: "<q"}[vt]
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        for _ in range(n_kv):
            key = rstr()
            vt = struct.unpack("<I", f.read(4))[0]
            v = rval(vt)
            if key.endswith("block_count"):
                return v
    sys.exit("block_count not found in GGUF metadata")


# ----------------------------------------------------------------------------
# llama-server probe (reuses the validated bench_ncmoe.py mechanics)
# ----------------------------------------------------------------------------
def gpu_mem_used():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    return int(out.decode().strip().split("\n")[0])


def _env():
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = OLLAMA_LIB + ":" + CUDA_LIB
    env["GGML_BACKEND_PATH"] = CUDA_LIB + "/libggml-cuda.so"   # load CUDA backend
    env["CUDA_VISIBLE_DEVICES"] = "0"
    return env


def _launch(gguf, ctx, n):
    cmd = [BIN, "--model", gguf, "--port", str(PORT), "--host", HOST,
           "--no-webui", "--offline", "-c", str(ctx), "-np", "1",
           "--no-log-prefix", "--no-log-timestamps", "--no-jinja",
           "--chat-template", "chatml", "--flash-attn", "auto",
           "-b", "512", "-ub", "512"]
    if n is not None:
        cmd += ["--n-cpu-moe", str(n)]
    log = open("/tmp/autotune_server.log", "w")
    log.write("CMD: " + " ".join(cmd) + "\n\n")
    log.flush()
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=_env()), log


def _wait_health(proc, timeout=180):
    url = f"http://{HOST}:{PORT}/health"
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:        # server died (OOM) — infeasible
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1)
    return False


_FILLER = ("Explain how a mixture-of-experts transformer routes tokens to experts, "
           "why offloading experts to system RAM is bandwidth-bound, and how a hybrid "
           "CPU/GPU split mitigates it across long contexts and many layers. ")


def _completion(n_predict, prompt_tokens=0):
    # prompt_tokens>0 builds a realistic prefill of ~that many tokens (~0.75 word/tok)
    if prompt_tokens > 0:
        reps = max(1, int(prompt_tokens / (len(_FILLER.split()) / 0.75)) + 1)
        prompt = _FILLER * reps
    else:
        prompt = _FILLER
    body = json.dumps({"prompt": prompt, "n_predict": n_predict,
                       "temperature": 0, "cache_prompt": False}).encode()
    req = urllib.request.Request(f"http://{HOST}:{PORT}/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode())


def probe(gguf, ctx, n, measure=False):
    """Launch llama-server with --n-cpu-moe n at context ctx. Returns a dict:
       {feasible, vram, decode_tps?}. Forces a short generation so the KV cache
       at the target context is actually allocated (catches KV-cache OOM)."""
    proc, log = _launch(gguf, ctx, n)
    try:
        if not _wait_health(proc):
            return {"feasible": False, "vram": None, "decode_tps": None}
        # a short gen forces KV-cache alloc at full ctx; OOM here => infeasible
        try:
            _completion(8)
        except Exception:
            if proc.poll() is not None:
                return {"feasible": False, "vram": None, "decode_tps": None}
            raise
        vram = gpu_mem_used()
        decode = None
        prefill = None
        if measure:
            # realistic usage: prefill ~half the context window, then time decode
            res = _completion(64, prompt_tokens=max(256, ctx // 2))
            vram = max(vram, gpu_mem_used())
            t = res.get("timings", {})
            decode = t.get("predicted_per_second")
            prefill = t.get("prompt_per_second")
        return {"feasible": True, "vram": vram, "decode_tps": decode,
                "prefill_tps": prefill}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
        time.sleep(3)


# ----------------------------------------------------------------------------
# Tuner
# ----------------------------------------------------------------------------
def tune(gguf, ctx, layers, margin, verbose=True):
    """Binary-search the smallest N in [0, layers] that loads + generates at ctx.
    Returns (n_opt, probes) where n_opt includes the safety margin."""
    def log(m):
        if verbose:
            print(m, flush=True)

    log(f"Model layers (block_count): {layers}")
    log(f"Target context: {ctx}")
    log(f"Search: smallest --n-cpu-moe that fits VRAM (monotonic feasibility).\n")

    # N = layers (all experts on CPU) is the safest config and should always fit.
    lo, hi = 0, layers
    feasible_cache = {}

    def feasible(n):
        if n not in feasible_cache:
            r = probe(gguf, ctx, n)
            feasible_cache[n] = r
            log(f"  probe N={n:<3} -> {'FIT  ' if r['feasible'] else 'OOM  '}"
                + (f"VRAM={r['vram']} MiB" if r["vram"] else ""))
        return feasible_cache[n]["feasible"]

    # sanity: the upper bound must fit, else nothing will
    if not feasible(hi):
        sys.exit(f"even --n-cpu-moe {hi} (all experts on CPU) does not load at "
                 f"ctx {ctx} — model/context too large for this machine.")

    # binary search for the lowest feasible N
    while lo < hi:
        mid = (lo + hi) // 2
        if feasible(mid):
            hi = mid
        else:
            lo = mid + 1
    cliff = lo  # lowest N that fits
    n_opt = min(layers, cliff + margin)
    log(f"\nOOM cliff at N={cliff} (N={cliff-1} OOMs). "
        f"Recommended N = {cliff} + margin {margin} = {n_opt}.")
    return n_opt, feasible_cache


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--model", help="Ollama model name (resolved via local manifest)")
    g.add_argument("--gguf", help="direct path to a .gguf file")
    ap.add_argument("--ctx", type=int, default=4096, help="context length (-c)")
    ap.add_argument("--margin", type=int, default=1,
                    help="back off this many layers above the OOM cliff (headroom)")
    ap.add_argument("--no-confirm", action="store_true",
                    help="skip the final throughput confirmation run")
    args = ap.parse_args()

    gguf = args.gguf or resolve_gguf(args.model)
    if not os.path.exists(gguf):
        sys.exit(f"GGUF not found: {gguf}")
    layers = gguf_block_count(gguf)

    n_opt, cache = tune(gguf, args.ctx, layers, args.margin)

    decode = None
    if not args.no_confirm:
        print(f"\nConfirming throughput at N={n_opt} "
              f"(prefill ~{max(256, args.ctx // 2)} tok) ...", flush=True)
        r = probe(gguf, args.ctx, n_opt, measure=True)
        decode = r["decode_tps"]
        pf = r.get("prefill_tps")
        print(f"  N={n_opt}: VRAM={r['vram']} MiB, "
              f"prefill={pf:.1f} tok/s, decode={decode:.2f} tok/s", flush=True)

    print("\n" + "=" * 56)
    print("RECOMMENDATION")
    print("=" * 56)
    print(f"  model:    {args.model or gguf}")
    print(f"  context:  {args.ctx}")
    print(f"  num_cpu_moe = {n_opt}")
    if decode:
        print(f"  measured decode: {decode:.2f} tok/s")
    print(f"\n  Ollama Modelfile:  PARAMETER num_cpu_moe {n_opt}")
    print(f"  Ollama API:        {{\"options\": {{\"num_cpu_moe\": {n_opt}}}}}")
    print(f"  Interactive:       /set parameter num_cpu_moe {n_opt}")
    print(f"\n  NOTE: valid for context {args.ctx}; re-tune if you change -c.")


if __name__ == "__main__":
    main()
