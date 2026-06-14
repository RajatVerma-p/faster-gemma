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

"""Benchmark the effect of llama-server --n-cpu-moe on this machine.

Drives the *bundled* Ollama llama-server binary directly (the same binary the
Ollama num_cpu_moe PR would pass --n-cpu-moe to), so we can measure the flag's
real decode-throughput effect WITHOUT building modified Ollama.

Compares:
  baseline  -> replicate Ollama's default auto-offload (no -ngl, heuristic placement)
  ncmoe N   -> -ngl 99 (all layers to GPU) + --n-cpu-moe N (experts of first N on CPU)

Reports prompt-eval + decode tok/s and peak VRAM for each config.
"""
import argparse, json, os, subprocess, sys, time, urllib.request, urllib.error

OLLAMA_LIB = os.environ.get("OLLAMA_LIB", "/usr/local/lib/ollama")
# RTX 2070 = compute 7.5, CUDA driver 12.4 -> cuda_v12 backend
CUDA_LIB = OLLAMA_LIB + "/cuda_v12"
BIN = OLLAMA_LIB + "/llama-server"
# Point this at a GGUF blob under ~/.ollama/models/blobs (set BENCH_GGUF), or pass --gguf.
MODEL = os.environ.get("BENCH_GGUF", "")
PORT = 38777
HOST = "127.0.0.1"


def gpu_mem_used():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    )
    return int(out.decode().strip().split("\n")[0])


def wait_health(proc, timeout=120):
    url = f"http://{HOST}:{PORT}/health"
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:  # server died (e.g. OOM) — fail fast
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1)
    return False


def launch(extra_args):
    base = [
        BIN, "--model", MODEL, "--port", str(PORT), "--host", HOST,
        "--no-webui", "--offline", "-c", "4096", "-np", "1",
        "--no-log-prefix", "--no-log-timestamps", "--no-jinja",
        "--chat-template", "chatml", "--flash-attn", "auto",
        "-b", "512", "-ub", "512",
    ]
    cmd = base + extra_args
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = OLLAMA_LIB + ":" + CUDA_LIB
    # ggml only loads the CPU backend unless told where the CUDA backend .so is
    # (this is exactly how Ollama spawns llama-server)
    env["GGML_BACKEND_PATH"] = CUDA_LIB + "/libggml-cuda.so"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    log = open(f"/tmp/llama_server_bench.log", "w")
    log.write("CMD: " + " ".join(cmd) + "\n")
    log.write("LD_LIBRARY_PATH: " + env["LD_LIBRARY_PATH"] + "\n\n")
    log.flush()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    return proc, log


def completion(prompt, n_predict):
    body = json.dumps({
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0,       # greedy, deterministic
        "cache_prompt": False,
    }).encode()
    req = urllib.request.Request(
        f"http://{HOST}:{PORT}/completion", data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode())


def run_config(label, extra_args, prompt, n_predict, warmup_predict=16):
    print(f"\n=== {label} ===", flush=True)
    print("args:", " ".join(extra_args), flush=True)
    proc, log = launch(extra_args)
    try:
        if not wait_health(proc):
            print("  SERVER FAILED TO START — see /tmp/llama_server_bench.log", flush=True)
            subprocess.run(["tail", "-20", "/tmp/llama_server_bench.log"])
            return None
        vram_loaded = gpu_mem_used()
        # warmup (compile/caches)
        completion(prompt, warmup_predict)
        peak = gpu_mem_used()
        # timed run
        res = completion(prompt, n_predict)
        peak = max(peak, gpu_mem_used())
        t = res.get("timings", {})
        out = {
            "label": label,
            "vram_loaded_mib": vram_loaded,
            "vram_peak_mib": peak,
            "prompt_n": t.get("prompt_n"),
            "prompt_tps": t.get("prompt_per_second"),
            "predicted_n": t.get("predicted_n"),
            "decode_tps": t.get("predicted_per_second"),
        }
        print(f"  VRAM loaded={out['vram_loaded_mib']} peak={out['vram_peak_mib']} MiB", flush=True)
        print(f"  prompt: {out['prompt_n']} tok @ {out['prompt_tps']:.1f} tok/s", flush=True)
        print(f"  decode: {out['predicted_n']} tok @ {out['decode_tps']:.2f} tok/s", flush=True)
        return out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
        time.sleep(3)


def main():
    global MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=MODEL,
                    help="path to the GGUF blob (or set BENCH_GGUF env)")
    ap.add_argument("--n-predict", type=int, default=128)
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--sweep", type=str, default="4,8,16,24,30",
                    help="comma list of N for --n-cpu-moe")
    args = ap.parse_args()
    MODEL = args.gguf
    if not MODEL:
        sys.exit("no model: pass --gguf <path> or set BENCH_GGUF (a blob under "
                 "~/.ollama/models/blobs)")

    # ~prompt-tokens worth of text (rough: ~0.75 word/token)
    prompt = ("Explain in detail how a mixture-of-experts transformer routes "
              "tokens to experts, why expert offloading to system RAM is "
              "bandwidth-bound, and how a hybrid CPU/GPU split mitigates it. ") * 8

    results = []
    # Baseline: Ollama's default — no -ngl, heuristic auto-placement
    r = run_config("baseline (auto-offload, no flag)", [], prompt, args.n_predict)
    if r:
        results.append(r)

    for n in [int(x) for x in args.sweep.split(",") if x.strip()]:
        r = run_config(f"-ngl 99 --n-cpu-moe {n}", ["-ngl", "99", "--n-cpu-moe", str(n)],
                       prompt, args.n_predict)
        if r:
            results.append(r)

    print("\n\n========== SUMMARY ==========")
    print(f"{'config':<34} {'VRAM MiB':>9} {'prompt t/s':>11} {'decode t/s':>11}")
    for r in results:
        print(f"{r['label']:<34} {r['vram_peak_mib']:>9} "
              f"{r['prompt_tps']:>11.1f} {r['decode_tps']:>11.2f}")
    if results:
        base = results[0]["decode_tps"]
        print(f"\nbaseline decode = {base:.2f} tok/s")
        for r in results[1:]:
            print(f"  {r['label']:<34} {r['decode_tps']:.2f} tok/s "
                  f"({r['decode_tps']/base:.2f}x)")


if __name__ == "__main__":
    main()
