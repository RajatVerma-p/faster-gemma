# Faster Gemma — Expert Offloading for Gemma 4 on 8GB GPU

Run Gemma 4 27B (MoE) and Gemma 4 12B on an NVIDIA GPU with only 8GB VRAM by keeping expert/FFN weights in system RAM and streaming them to GPU on demand via async PCIe DMA transfers.

Inspired by Apple's on-device 20B MoE inference approach (experts on flash, loaded to DRAM per-prompt), adapted for desktop GPU: experts reside in pinned system RAM and are copied to GPU through PCIe 3.0/4.0 at 12-25 GB/s — 5-10x faster than Apple's NAND path.

## Hardware Requirements

| Component | Minimum | This System |
|-----------|---------|-------------|
| GPU | NVIDIA with 8GB VRAM, compute capability ≥7.0 | RTX 2070 (7.78 GB, compute 7.5) |
| System RAM | 32 GB (12B) / 64 GB (27B at FP16) / 16 GB (27B at Q4) | 125 GB |
| PCIe | 3.0 x16 or better | PCIe 3.0 x16 (~12 GB/s) |
| CUDA | Driver ≥12.0 | 12.4 |
| Storage | ~30 GB free for model downloads | — |

## Prerequisites

### 1. Obtain a Hugging Face Access Token

Gemma 4 models are gated — you must accept Google's license and authenticate with Hugging Face.

**Step 1: Create a Hugging Face account**
- Go to https://huggingface.co/join
- Sign up with email or GitHub/Google account
- Verify your email address

**Step 2: Accept the Gemma model license**
- Visit the model page: https://huggingface.co/google/gemma-4-26B-A4B-it
- (For 12B: https://huggingface.co/google/gemma-4-12b-it)
- Click "Agree and access repository" to accept Google's usage license
- You may need to fill in your name/organization and agree to terms of use
- Wait for access to be granted (usually instant, sometimes up to a few minutes)

**Step 3: Create an access token**
- Go to https://huggingface.co/settings/tokens
- Click "New token"
- Name: `faster-gemma` (or anything descriptive)
- Type: select **Read** (sufficient for downloading models)
- Click "Generate"
- Copy the token (starts with `hf_...`) — you won't see it again

**Step 4: Configure the token locally**

Option A — CLI login (recommended):
```bash
~/.venv/bin/pip install huggingface_hub
~/.venv/bin/huggingface-cli login
# Paste your token when prompted
```

Option B — Environment variable:
```bash
export HF_TOKEN="hf_your_token_here"
```

Option C — Add to shell profile for persistence:
```bash
echo 'export HF_TOKEN="hf_your_token_here"' >> ~/.bashrc
source ~/.bashrc
```

**Verify access:**
```bash
~/.venv/bin/python3 -c "
from huggingface_hub import HfApi
api = HfApi()
api.model_info('google/gemma-4-26B-A4B-it')
print('Access confirmed!')
"
```

### 2. Install NVIDIA Drivers and CUDA

Verify your setup:
```bash
nvidia-smi                    # Should show your GPU
python3 -c "import torch; print(torch.cuda.is_available())"  # Should print True
```

If not installed, see: https://docs.nvidia.com/cuda/cuda-installation-guide-linux/

## Installation

```bash
# Clone and enter the project
git clone https://github.com/RajatVerma-p/faster-gemma.git
cd faster-gemma

# Install dependencies (a virtualenv is recommended)
pip install -r requirements.txt
```

### Verify installation:
```bash
~/.venv/bin/python3 -c "
import torch, transformers, safetensors, huggingface_hub
print(f'PyTorch: {torch.__version__}')
print(f'CUDA: {torch.version.cuda}')
print(f'GPU: {torch.cuda.get_device_name(0)}')
print(f'Transformers: {transformers.__version__}')
print('All dependencies OK')
"
```

## Usage

### Run inference (27B MoE model):
```bash
~/.venv/bin/python3 run.py \
    --model google/gemma-4-26B-A4B-it \
    --prompt "Explain quantum computing in simple terms." \
    --max-tokens 256 \
    --temperature 0.7 \
    --gpu-budget-gb 7.0
```

### Run inference (12B dense model):
```bash
~/.venv/bin/python3 run.py \
    --model google/gemma-4-12b-it \
    --prompt "Write a Python function for binary search." \
    --max-tokens 256 \
    --gpu-budget-gb 7.0
```

### All CLI options:
```
--model           HuggingFace model name (default: google/gemma-4-26B-A4B-it)
--prompt          Input prompt text
--max-tokens      Maximum tokens to generate (default: 128)
--temperature     Sampling temperature (default: 0.7)
--top-p           Nucleus sampling threshold (default: 0.9)
--gpu-budget-gb   GPU memory budget in GB (default: 7.0)
--quantization    Weight quantization: none, q4_0, nf4, int8 (default: q4_0)
--max-context     Maximum context length (default: 4096)
--cache-dir       Custom model cache directory
--device          CUDA device (default: cuda:0)
```

### Run benchmarks:
```bash
~/.venv/bin/python3 benchmark.py \
    --model google/gemma-4-26B-A4B-it \
    --max-tokens 64 \
    --device cuda:0
```

### Auto-tune Ollama's MoE CPU-offload (`num_cpu_moe`)

A separate, self-contained tool that finds the best number of MoE expert layers to
keep on the CPU for a given model, GPU, and context length — the value you'd pass to
`llama-server --n-cpu-moe` (exposed in Ollama as `num_cpu_moe`, see
[ollama/ollama#16688](https://github.com/ollama/ollama/pull/16688)).

Throughput and VRAM are both monotonic in this number, so the optimum is simply *the
lowest offload that still fits in VRAM*. The tuner binary-searches that OOM cliff
(~6 model loads) instead of grid-sweeping, and accounts for the fact that the optimal
value rises with context length (a bigger KV cache crowds out GPU-resident experts).

```bash
# tune one model at one context (drives the bundled Ollama llama-server directly)
~/.venv/bin/python3 autotune_ncmoe.py --model gemma4-26b-offload --ctx 8192

# sweep several MoE models across contexts
~/.venv/bin/python3 autotune_matrix.py \
    --models qwen3:30b-a3b mixtral:8x7b deepseek-v2:16b \
    --contexts 4096 8192 16384 32768
```

`bench_ncmoe.py` is the lower-level benchmark that measures decode tok/s and VRAM for
a baseline-vs-`--n-cpu-moe` sweep. On an 8 GB RTX 2070, picking the value this way was
~15% faster decode than Ollama's default whole-layer auto-offload.

## How It Works

### Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                    System RAM (125 GB)                    │
│  ┌─────────────────────────────────────────────────┐    │
│  │         Pinned Expert Store (~14 GB)             │    │
│  │  Layer 0: [Expert 0][Expert 1]...[Expert 127]   │    │
│  │  Layer 1: [Expert 0][Expert 1]...[Expert 127]   │    │
│  │  ...                                            │    │
│  │  Layer 29: [Expert 0][Expert 1]...[Expert 127]  │    │
│  └──────────────────────┬──────────────────────────┘    │
│                         │ PCIe 3.0 x16 (~12 GB/s)       │
│                         │ Async DMA (non_blocking=True)  │
└─────────────────────────┼───────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────┐
│                   GPU VRAM (7.78 GB)                      │
│                                                          │
│  ┌──────────────────────────────────────────────────┐   │
│  │  GPU-Resident (always loaded):                    │   │
│  │  • Embeddings + LM head        (~0.5 GB)         │   │
│  │  • All attention layers         (~1.5 GB)         │   │
│  │  • Layer norms                  (~few MB)         │   │
│  │  • Router weights               (~few MB)         │   │
│  │  • Shared expert                (~0.5 GB)         │   │
│  └──────────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────┐   │
│  │  Double Buffer (swapped per layer):               │   │
│  │  • Buffer A: current layer's active experts       │   │
│  │  • Buffer B: next layer's experts (loading)       │   │
│  └──────────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────┐   │
│  │  KV Cache                       (~1-2 GB)         │   │
│  └──────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

### Key Mechanisms

1. **Weight Partitioning**: Model weights are split at load time. Attention, embeddings, routers, and shared experts stay on GPU permanently. Routed experts (or dense FFN layers for 12B) go to pinned system RAM.

2. **Double-Buffered Transfer**: Two GPU buffers alternate — compute runs on buffer A (current layer's experts) while buffer B loads the next layer's experts from RAM via async DMA.

3. **Router-Guided Prefetch**: Before processing each MoE layer, the router network (tiny, always on GPU) determines which top-8 experts are needed. Only those are transferred.

4. **LRU Expert Cache**: Recently-used experts are kept on GPU. During autoregressive generation, consecutive tokens often route to the same experts, yielding high cache hit rates and skipping redundant transfers.

5. **Latency Hiding**: On PCIe 3.0, transferring 8 experts (~28 MB) takes ~2.3ms. Attention computation on RTX 2070 takes ~3-8ms per layer. The transfer is mostly hidden behind compute.

### Model Support

| Model | Type | Total Params | Active Params | RAM Needed (Q4) | Strategy |
|-------|------|-------------|---------------|-----------------|----------|
| Gemma 4 27B A4B | MoE | 26B | ~4B | ~14 GB | Expert offloading (128 experts, top-8) |
| Gemma 4 12B | Dense | 12B | 12B | ~5 GB | FFN layer offloading (48 layers) |

## Project Structure

```
faster_gemma/
├── config.py              # Configuration dataclasses
├── model_loader.py        # Weight partitioning and loading
├── memory_manager.py      # Pinned RAM store, GPU buffers, async DMA engine
├── expert_cache.py        # LRU cache for GPU-resident experts
├── prefetch.py            # Prefetch scheduling strategies
├── offloaded_model.py     # Custom forward pass with offloading
├── run.py                 # CLI inference entry point
├── benchmark.py           # Performance measurement
├── autotune_ncmoe.py      # Auto-tune Ollama num_cpu_moe (binary-search the OOM cliff)
├── autotune_matrix.py     # Sweep the tuner across models x context lengths
├── bench_ncmoe.py         # Baseline-vs--n-cpu-moe decode/VRAM benchmark
├── requirements.txt       # Python dependencies
└── tests/
    ├── test_memory_manager.py   # Property-based tests for DMA transfers
    ├── test_expert_cache.py     # Property-based tests for LRU cache
    └── test_correctness.py      # Integration tests with synthetic weights
```

## Running Tests

```bash
# Run all tests
~/.venv/bin/python3 -m pytest tests/ -v

# Run only CPU-safe tests (no GPU required)
~/.venv/bin/python3 -m pytest tests/test_expert_cache.py -v

# Run with hypothesis verbose output
~/.venv/bin/python3 -m pytest tests/ -v --hypothesis-show-statistics
```

## Troubleshooting

### "CUDA out of memory"
- Reduce `--gpu-budget-gb` (try 6.0)
- Reduce `--max-context` (try 2048)
- Close other GPU applications (`nvidia-smi` to check)
- If running a desktop, Xorg/Wayland uses ~12-50 MiB

### "401 Unauthorized" when downloading model
- Verify you accepted the model license on huggingface.co
- Re-run `huggingface-cli login` with a fresh token
- Check token has "Read" permission

### Slow generation speed
- Verify PCIe is running at full speed: `cat /sys/bus/pci/devices/0000:XX:00.0/current_link_speed`
  (should show 8.0 GT/s during inference, may idle at 2.5 GT/s)
- Use Q4_0 quantization to reduce transfer size
- Increase `max_experts_cached_per_layer` in config if RAM allows

### PyTorch CUDA version mismatch warning
- Safe to ignore if `torch.cuda.is_available()` returns True
- PyTorch's CUDA runtime is forward-compatible with newer drivers

## Measured Performance (RTX 2070, PCIe 3.0, FP16)

Gemma 4 26B A4B, measured with `benchmark.py`:

| Metric | Value |
|--------|-------|
| GPU memory after load | 4.56 GB |
| Peak GPU memory (generation) | 5.27 GB |
| PCIe transfer bandwidth | ~7 GB/s |
| Prefill | ~4-7 tok/s |
| Decode | ~2 tok/s |

Decode is bottlenecked by streaming 8 experts × 30 layers from RAM per token
(~240 transfers/token at ~11 MB each). The GPU-resident expert cache
(`max_experts_cached_per_layer`) is kept small (2/layer) to fit the 8 GB budget;
since top-8 routing exceeds that, decode-time cache hits are rare. Raising the
cache or using 4-bit quantization (to shrink transfers ~4x) would improve decode
throughput at the cost of more VRAM.

## Changelog

### v0.4 (in progress) — compile + async expert process

Two changes toward beating Ollama (14.8 tok/s).

- **Change 1 — per-layer `torch.compile` (DONE, bit-exact):** fuses the
  scaffolding kernels, 50 → 23 ms/token; decode **6.6 → 7.8 tok/s**. Needs the
  manual StaticCache decode loop (`_generate_static`); enabled by `compile_model=True`.
- **Change 2 — async cold-expert process (BUILT, qualified negative):** the cold
  (CPU) expert matmul runs in a `spawn` worker holding the bf16 weights in shared
  memory, over a numpy/`Pipe` transport (torch-tensor/`mp.Queue` was 36× slower —
  the bug that initially made it lose). Four `async_experts` modes; measured
  (compiled, teacher-forced parity):

  | mode | tok/s | vs off | parity |
  |---|---|---|---|
  | `off` | 7.81 | 1.00× | — |
  | `overlap` (same-layer, exact) | 7.12 | 0.91× | 100% bit-exact |
  | `pipeline` (one-layer-behind) | **9.20** | **1.18×** | 73% (lossy) |

  The exact overlap isn't faster (the ~30-48 ms cold matmul exceeds the one-layer
  GPU hiding window); the fast one is lossy (cold passes through a joint nonlinear
  norm one layer stale). **Neither beats Ollama alone.** MKL is current and the
  i9-7960X (no AVX512-bf16/VNNI/AMX) is the CPU matmul ceiling — so Change 3
  (grouped-GEMM + int4 to *shrink* the matmul) is the real lever, not hiding it.
  Default `async_experts="off"`.

### v0.3.0 — CPU/GPU hybrid expert compute (3.4× faster decode)

Reworked the offloading strategy after a head-to-head benchmark against Ollama
(llama.cpp) on the same RTX 2070 + i9-7960X exposed *why* v0.2.0 was slow.

**Root cause (measured):** v0.2.0 streamed expert *weights* to the GPU each token.
At Gemma 4's 8-experts × 30-layers that's ~2.85 GB/token over a PCIe-3.0 bus
measured at ~7 GB/s ⇒ a ~400 ms/token hard floor (~2.5 tok/s). **PCIe bandwidth,
not compute, was the wall** — and no quantization closes a 7 GB/s gap (Q4 streaming
tops out ~9.8 tok/s, still under Ollama).

**Fix — compute experts where the weights live.** Following the same insight Ollama
uses, expert weights now stay in RAM and the expert FFN runs on the 16-core AVX512
CPU in bf16 (no weight bus traffic; only tiny activation vectors cross). On top of
that, a **hybrid hot-expert cache**: routing is ~58% concentrated in each layer's
top-8 experts, so the hottest `gpu_hot_experts_per_layer` (default 12) are kept
resident on the GPU as **int8** and computed there (≈free), while the cold tail
runs on the CPU. A warmup pass (`OffloadedGemmaModel.warmup()`) profiles routing on
a sample prompt and promotes the hot set.

**Measured (Gemma 4 26B A4B, RTX 2070, greedy):**

| Metric | v0.2.0 | v0.3.0 | Ollama (llama.cpp) |
|---|---|---|---|
| Decode | 2.0 tok/s | **6.7 tok/s** | 14.8 tok/s |
| Prefill | 3.6–6.5 tok/s | **17–22 tok/s** | ~54 tok/s |
| Peak GPU memory | 5.27 GB | 6.64 GB | 6.66 GB |
| Expert compute on GPU | 0% | ~50% | 0% (all CPU) |

**Honest outcome — we did not beat Ollama on decode.** Profiling shows the ceiling
is **HuggingFace's eager-mode Python overhead: ~48 ms/token (~21 tok/s) for the
non-expert scaffolding alone** (30 layers × ~1.5 ms attention/norm/router dispatch +
lm_head), *before any expert work*, plus an unavoidable per-layer GPU↔CPU sync
whenever a layer hits a cold expert (always, with top-8 routing on an 8 GB cache).
Ollama's compiled C++ runs the entire model — experts included — in ~67 ms with no
per-layer Python tax.

**Optimization attempts (all measured, none beat Ollama's 14.8 tok/s decode):**

| Approach | Decode | Why it didn't win |
|---|---|---|
| Stream weights to GPU (v0.2.0) | 2.0 | PCIe-bound: 2.85 GB/token over 7 GB/s |
| **CPU experts + int8 GPU hot cache (current)** | **6.7** | best achievable; see below |
| Push GPU hot cache to int4 @ 22/layer | — | decode touches 52 unique experts/layer; cache can't cover it |
| Full CPU (no GPU) | 5.2 | attention + lm_head slow in CPU eager |
| `torch.compile` whole decoder | ~5 | expert forward graph-breaks → shape recompiles cost > savings |
| `torch.compile` attention only | 7.0 | attention isn't the bottleneck |
| CPU/GPU overlap via threads | — | Python GIL blocks concurrent CPU matmul + GPU dispatch |

**Decisive measurement.** A full decode step is **50 ms scaffolding + 97 ms expert
branch**. The expert branch is ~9 ms GPU + ~88 ms CPU, of which only ~32 ms is actual
CPU matmul — **the other ~56 ms is GPU↔CPU sync stall** from HF's sequential
per-layer loop. And `torch.compile` proved the 50 ms scaffolding could drop to 14.5 ms
*if* the expert path didn't break the graph.

**Verified head-to-head (same model, same RTX 2070, fair prompt lengths):**

| Metric | This engine | Ollama (llama.cpp) | Result |
|---|---|---|---|
| Decode (1 token) | 6.7 tok/s | 14.8 tok/s | loss |
| Prefill 512 tok | 117 tok/s | 450 tok/s | loss |
| Prefill 1024 tok | 152 tok/s | 883 tok/s | loss |
| Peak GPU memory | 6.64 GB | 6.66 GB | ~tie |

(An earlier draft cited Ollama prefill as "~54 tok/s" — that was a measurement
artifact from tiny conversational prompts. Measured fairly at 512/1024-token
prompts, Ollama prefills at 450–883 tok/s. Our prefill scales with length too
but does not overtake it. Reported here corrected, to avoid a false claim.)

**v0.3 did not beat Ollama, but a measured path to do so exists.**
Within v0.3's eager hybrid design, every quick lever was exhausted (weight streaming,
CPU experts, int8/int4 GPU hot cache, naive `torch.compile`, attention-only compile,
CPU/GPU *thread* overlap, batched prefill). But precise CUDA-event profiling corrected
the root-cause diagnosis and revealed two real, **measured** wins that v0.3 leaves on
the table:

- **Scaffolding kernel fusion:** the ~47 ms/token attention+norm+router+lm_head cost is
  GPU-kernel time (not Python dispatch — that's already pipelined to ~0). `torch.compile`
  fuses it to **14.2 ms** (3.3×), but v0.3 can't capture it because the expert path graph-breaks
  every layer. v0.4 restructures the layer so the compiled region spans norms+attention.
- **Async expert pipeline:** the expert branch's ~88 ms is mostly GPU↔CPU *sync stall*,
  not compute. A `multiprocessing` worker (threads are GIL-blocked, measured 0.96×) gives
  **1.56× overlap** in a validated proxy, hiding the stall behind GPU work.

Projected with both: ~20 ms scaffolding + ~40 ms overlapped experts ≈ **18 tok/s,
beating Ollama's 14.8**. This is a
~3–4 day build (the async expert worker is the bulk), not a tuning tweak, and is not yet
implemented. **For serving Gemma 4 26B on 8 GB *today*, use Ollama** (native GGUF route,
in the "expose over Ollama" section). v0.3's lasting value is the quantified analysis
that turned a vague "it's slow" into a costed, de-risked optimization plan.

**Where we now win:** decode improved 3.4× (2.0 → 6.7 tok/s), and the engine is
competitive on memory. The exercise quantified the real bottleneck precisely:
for single-GPU consumer inference, **moving activations to the weights (CPU compute)
beats moving weights to the compute (GPU streaming)** — the opposite of the
flash-offload framing, because PCIe is far slower than Apple's NAND-vs-DRAM gap.

Key knobs (`config.py`): `gpu_hot_experts_per_layer` (GPU int8 hot cache size),
`cpu_threads` (expert matmul threads, default 16 = physical cores).

### v0.2.0 — Working implementation against real Gemma 4 26B A4B

First version that runs end-to-end and generates text. Validated against the
actual `google/gemma-4-26B-A4B-it` checkpoint on an RTX 2070 (8 GB). Peak GPU
memory 5.27 GB; experts streamed from pinned RAM over PCIe.

**Architecture change — expert streaming inside HuggingFace modules.** The v0.1.0
hand-written forward pass could not faithfully replicate Gemma 4's actual
decoder (dual-branch shared-MLP + MoE sharing one residual, two RoPE schemes —
proportional partial-rotary for global layers vs default for sliding, QK-norm,
√hidden embedding scaling, `weight`-only RMSNorm). Instead, v0.2.0 reuses
HuggingFace's correct Gemma 4 compute and injects offloading surgically: each
`Gemma4TextExperts.forward` is patched to stream only the router-hit experts
from pinned CPU RAM to GPU per forward (`offloaded_model.py:_streaming_experts_forward`).

**Corrections after inspecting the real checkpoint** (earlier estimates were wrong):
- Model id is `google/gemma-4-26B-A4B-it` (case-sensitive), not `gemma-4-27b-a4b-it`.
- Real config: 30 layers, hidden 2816, `moe_intermediate_size` 704 (not 15360),
  128 experts top-8, GELU (not SwiGLU), `head_dim` 256 sliding / 512 global,
  K=V weight sharing, sliding window 1024, tied embeddings (no separate `lm_head`).
- Experts are stored **packed** per layer (`experts.gate_up_proj` [128, 1408, 2816]
  + `experts.down_proj` [128, 2816, 704]) under the `model.language_model.` prefix,
  not as individual per-expert tensors.
- Per-expert size is ~11.34 MB (FP16), not the ~3.5 MB originally assumed.

**Fixes:**
- Upgraded `transformers` to ≥5.11 (required for the `gemma4` architecture).
- KV cache rewritten to be per-layer and sliding-window aware: sliding layers
  retain only the last 1024 tokens, cutting KV cache from ~2 GB to ~0.28 GB at
  4K context (24/30 layers no longer scale with context length).
- Capped GPU-resident expert cache to `max_experts_cached_per_layer = 2` (was 16);
  16/layer × 30 layers = ~10 GB caused OOM.
- Dropped unused vision/audio/multimodal towers (~1 GB) for text-only inference.
- Re-tie LM head to GPU embeddings after the device move (the tie broke when
  `embed_tokens` was reassigned, leaving `lm_head` stranded on CPU).
- Fixed expert-buffer `IndexError` when the per-token expert union exceeded buffer
  slots (now chunked).

> **Note:** the "How It Works" diagram and the double-buffer / router-prefetch /
> LRU-hit-rate descriptions above reflect the v0.1.0 design intent. The shipping
> v0.2.0 path streams hit experts on demand inside the HF experts module; the
> standalone `memory_manager.py` / `prefetch.py` / `expert_cache.py` components
> remain in the tree (and under test) as reusable building blocks.

### v0.1.0 — Initial design (not functional)

Hand-written offloaded forward pass with a pinned-RAM expert store, double-buffered
GPU transfers, router-guided prefetch, and an LRU expert cache. Component unit
tests passed, but full inference was never validated against a real checkpoint and
relied on incorrect architecture assumptions (see v0.2.0 corrections).

## References

- [Apple's On-Device MoE Approach](https://medium.com/@wanghanlunjason/apple-isnt-just-calling-gemini-it-stuffed-a-20-billion-parameter-model-into-your-iphone-c18fdd8b6436)
- [Gemma 4 Documentation](https://ai.google.dev/gemma/docs/core)
- [LLM in a Flash (Apple, 2023)](https://arxiv.org/abs/2312.11514)
- [Instruction-Following Pruning (Apple, 2025)](https://arxiv.org/abs/2504.15855)
