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
Offloaded Gemma 4 model with expert offloading.

Strategy: reuse HuggingFace's correct Gemma 4 compute (attention, RoPE,
routing, norms) but keep the large routed-expert weight tensors in pinned
CPU RAM. Each Gemma4TextExperts module is patched so that, per forward,
only the experts actually hit by the router are streamed from pinned RAM
to the GPU — mirroring Apple's on-device MoE approach, but over PCIe
instead of flash.

This keeps ~4.5 GB of non-expert weights resident on an 8 GB GPU while the
~42 GB of experts live in system RAM (or ~10 GB quantized).
"""

import torch
import torch._dynamo
import torch.nn.functional as F
from types import MethodType

from transformers import Gemma4ForConditionalGeneration

from config import OffloadConfig, ModelArchConfig


EXPERT_MARKER = ".experts."

# Fixed StaticCache length ladder for compiled decode. Bucketing keeps the K/V
# shape (a compile guard) constant across calls of differing length, so each
# bucket compiles once and is replayed instead of recompiling per request.
_CACHE_BUCKETS = (256, 512, 1024, 2048, 4096)


@torch.compiler.disable(recursive=True)
def _hybrid_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """Hybrid CPU+GPU expert forward.

    Marked @torch.compiler.disable so that when the decoder is torch.compiled,
    this dynamic, data-dependent expert path becomes a CLEAN graph break instead
    of polluting the graph with per-token token-grouping shapes (which otherwise
    triggers endless recompiles). The compiled scaffolding around it then sees
    only the static decode shape [1, hidden] and runs at ~14 ms/token vs ~48 ms
    eager.

    Measured on RTX 2070 + i9-7960X: streaming expert weights to GPU is
    PCIe-bound (~2.5 tok/s). Computing experts on 16 AVX512 cores in bf16
    avoids the bus (~15-17 tok/s expert-only). Gemma 4 routing is moderately
    concentrated (top-8 experts/layer capture ~58% of routings), so we keep
    the hottest experts resident on GPU and compute those there (fast matmul,
    zero transfer), while cold experts compute on CPU concurrently.

    GPU-resident hot experts: self._gpu_gate_up / self._gpu_down (or None).
    self._gpu_eids: set of expert ids resident on GPU.
    Cold expert weights stay on CPU in bf16: self.gate_up_proj / self.down_proj.
    """
    device = hidden_states.device
    in_dtype = hidden_states.dtype
    gpu_eids = self._gpu_eids

    # Determine hits on the GPU (cheap, stays on device).
    with torch.no_grad():
        idx_flat = top_k_index.flatten()
        hit = torch.unique(idx_flat).tolist()

    # During warmup profiling, record per-expert hit counts.
    if self._hit_log is not None:
        for eid in idx_flat.tolist():
            self._hit_log[eid] += 1

    cpu_hits = [e for e in hit if e != self.num_experts and e not in gpu_eids]
    gpu_hits = [e for e in hit if e != self.num_experts and e in gpu_eids]

    final = torch.zeros_like(hidden_states)
    self._cpu_count += len(cpu_hits)

    worker = self._cold_worker
    # Async overlap modes apply ONLY to single-token decode. Prefill (T>1)
    # computes cold experts synchronously so the FIRST generated token — and the
    # whole prompt representation — stay numerically exact.
    decode = hidden_states.shape[0] == 1
    # "pipeline": cold lands ONE LAYER LATE (big overlap window = next layer's
    #   attention, but a stale cold term through the joint norm → lossy).
    # "overlap": cold collected THIS layer before the combine (smaller window =
    #   this layer's hot-expert GPU work, but numerically identical to "off").
    pipeline = (self._async_mode == "pipeline" and decode)
    same_layer = (self._async_mode == "overlap" and decode)

    # --- Dispatch this layer's cold to the worker so it computes while the GPU
    # runs this layer's hot experts below. (pipeline collects the PREVIOUS
    # layer's result after the GPU branch; overlap collects THIS layer's.)
    had_prev = False        # a PREVIOUS layer's cold is in flight (pipeline)
    dispatched = False      # THIS layer dispatched cold to the worker
    if pipeline or same_layer:
        had_prev = worker.pending > 0
        if cpu_hits:
            h_cpu = hidden_states.to("cpu", torch.bfloat16)
            idx_cpu = top_k_index.to("cpu")
            w_cpu = top_k_weights.to("cpu", torch.bfloat16)
            worker.dispatch(self._layer_idx, h_cpu, idx_cpu, w_cpu, cpu_hits)
            dispatched = True

    # --- Cold branch (off / sync / prefill): compute now and add immediately.
    elif cpu_hits:
        h_cpu = hidden_states.to("cpu", torch.bfloat16)
        idx_cpu = top_k_index.to("cpu")
        w_cpu = top_k_weights.to("cpu", torch.bfloat16)
        if worker is not None:
            # sync: compute on the worker process (shared-memory weights).
            # Bit-exact vs the inline path — same ops, different PID.
            final_cpu = worker.compute(
                self._layer_idx, h_cpu, idx_cpu, w_cpu, cpu_hits)
        else:
            mask_cpu = F.one_hot(idx_cpu, num_classes=self.num_experts).permute(2, 1, 0)
            final_cpu = torch.zeros_like(h_cpu)
            for eid in cpu_hits:
                top_k_pos, token_idx = torch.where(mask_cpu[eid])
                cur = h_cpu[token_idx]
                gate, up = F.linear(cur, self.gate_up_proj[eid]).chunk(2, dim=-1)
                out = F.linear(self.act_fn(gate) * up, self.down_proj[eid])
                out = out * w_cpu[token_idx, top_k_pos, None]
                final_cpu.index_add_(0, token_idx, out)
        final += final_cpu.to(device, in_dtype)

    # GPU branch: run hot experts on the GPU (weights resident, int8 + per-row scale).
    # In pipeline mode this is the work that overlaps the worker's cold matmul.
    if gpu_hits and self._gpu_gate_up is not None:
        h_gpu = hidden_states.to(torch.float16)
        w_gpu = top_k_weights.to(torch.float16)
        # Change 3a: at single-token decode, all hot experts share the SAME input
        # row, so run the whole set through one fused grouped int8-dequant GEMV
        # (2 launches) instead of a per-expert dequant+F.linear loop (~24 launches
        # /layer). Dequant happens in registers — no fp16 weight materialized.
        if self._fused_hot and h_gpu.shape[0] == 1:
            from fused_expert_kernel import grouped_int8_gemv
            slots = torch.tensor([self._gpu_slot[e] for e in gpu_hits],
                                 device=device, dtype=torch.long)
            n = slots.shape[0]
            xb = h_gpu.expand(n, h_gpu.shape[1]).contiguous()
            gu_out = grouped_int8_gemv(xb, self._gpu_gate_up[slots],
                                       self._gpu_gu_scale[slots].squeeze(-1))
            gate, up = gu_out.chunk(2, dim=-1)
            mid = (self.act_fn(gate) * up).contiguous()
            dn_out = grouped_int8_gemv(mid, self._gpu_down[slots],
                                       self._gpu_dn_scale[slots].squeeze(-1))  # [n,H]
            # Router weight per hit expert: position of eid in this token's top-k.
            idx0 = top_k_index[0]
            pos = torch.stack([(idx0 == e).nonzero()[0, 0] for e in gpu_hits])
            rw = w_gpu[0, pos]  # [n]
            final[0] += (dn_out * rw[:, None]).to(in_dtype).sum(0)
            self._gpu_count += n
        else:
            mask_gpu = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
            for eid in gpu_hits:
                slot = self._gpu_slot[eid]
                top_k_pos, token_idx = torch.where(mask_gpu[eid])
                cur = h_gpu[token_idx]
                # Dequantize int8 weights on the fly: w = q.float * scale[:,None]
                gu_w = self._gpu_gate_up[slot].to(torch.float16) * self._gpu_gu_scale[slot]
                dn_w = self._gpu_down[slot].to(torch.float16) * self._gpu_dn_scale[slot]
                gate, up = F.linear(cur, gu_w).chunk(2, dim=-1)
                out = F.linear(self.act_fn(gate) * up, dn_w)
                out = out * w_gpu[token_idx, top_k_pos, None]
                final.index_add_(0, token_idx, out.to(in_dtype))
                self._gpu_count += 1

    # --- Collect cold results.
    if same_layer:
        # "overlap": collect THIS layer's own cold (dispatched above, computed
        # concurrently with the hot-expert GPU work) and add it before returning.
        # cold_N and hot_N are both present → bit-identical to the inline path;
        # the only thing hidden is the worker latency behind the GPU branch.
        if dispatched:  # this layer had cold experts to compute
            _, cold = worker.collect()
            final += cold.to(device, in_dtype)
    elif pipeline:
        # "pipeline": the PREVIOUS layer's dispatch has been computing during
        # this whole layer (incl. the next attention), so its wait is fully
        # hidden. Adding it HERE makes each cold contribution land one decoder
        # layer late — the one-layer-behind approximation (lossy; see parity).
        if self._drain_after:
            # Last MoE layer of the token: drain the pipeline so the worker is
            # empty before the next token starts (no cross-token leakage). This
            # synchronous wait (~1 layer) is the one un-hidden cold cost/token.
            while worker.pending > 0:
                _, cold = worker.collect()
                final += cold.to(device, in_dtype)
        elif had_prev:
            _, prev_cold = worker.collect()
            final += prev_cold.to(device, in_dtype)

    return final


class OffloadedGemmaModel:
    """Wraps a HuggingFace Gemma 4 model with expert RAM-offloading.

    Non-expert weights are placed on GPU; expert weight tensors stay in
    pinned CPU memory and are streamed to GPU per forward pass.
    """

    def __init__(self, hf_model, arch: ModelArchConfig, config: OffloadConfig,
                 device: str, dtype: torch.dtype):
        self.model = hf_model
        self.arch = arch
        self.config = config
        self.device = device
        self.dtype = dtype
        self._cold_worker = None  # ColdExpertWorker, started lazily

    def start_cold_worker(self):
        """Spawn the cold-expert compute process and attach it to every expert
        module (v0.4 Change 2). The packed bf16 cold-expert weights are moved
        into shared memory in place so the worker reads them at zero copy.

        Idempotent; only does anything when config.async_experts != "off".
        """
        if self.config.async_experts == "off" or self._cold_worker is not None:
            return

        from expert_worker import ColdExpertWorker

        expert_mods = [m for m in self.model.modules()
                       if type(m).__name__ == "Gemma4TextExperts"]
        # Order by layer index so list position == layer index in the worker.
        expert_mods.sort(key=lambda m: m._layer_idx)
        gate_up = [m.gate_up_proj.data for m in expert_mods]
        down = [m.down_proj.data for m in expert_mods]

        worker = ColdExpertWorker(gate_up, down, self.arch.num_experts,
                                  cpu_threads=self.config.cpu_threads)
        worker.start()
        self._cold_worker = worker
        mode = self.config.async_experts
        for m in expert_mods:
            m._cold_worker = worker
            m._async_mode = mode
            m._drain_after = False
        # The last MoE layer drains the pipeline each token so no cold result
        # leaks into the next token's layer 0 (see _hybrid_experts_forward).
        expert_mods[-1]._drain_after = True

    def stop_cold_worker(self):
        if self._cold_worker is not None:
            self._cold_worker.stop()
            self._cold_worker = None
            for m in self.model.modules():
                if hasattr(m, "_cold_worker"):
                    m._cold_worker = None
                    m._async_mode = "off"

    @classmethod
    def from_pretrained(cls, arch: ModelArchConfig, config: OffloadConfig,
                        device: str, dtype: torch.dtype):
        """Load the model, place experts in pinned RAM and everything else on GPU."""
        model = Gemma4ForConditionalGeneration.from_pretrained(
            config.model_name,
            dtype=dtype,
            low_cpu_mem_usage=True,
        )
        model.eval()

        # Drop multimodal towers we don't need for text inference (~1 GB).
        _drop_unused_multimodal(model)

        # Use all physical cores for the CPU expert matmuls.
        if config.cpu_threads > 0:
            torch.set_num_threads(config.cpu_threads)

        # Partition: cold experts compute on CPU (weights in RAM, bf16); the
        # hottest experts per layer are later promoted to GPU (see warmup()).
        for name, module in model.named_modules():
            cls_name = type(module).__name__
            if cls_name == "Gemma4TextExperts":
                with torch.no_grad():
                    module.gate_up_proj.data = module.gate_up_proj.data.to(torch.bfloat16).contiguous()
                    module.down_proj.data = module.down_proj.data.to(torch.bfloat16).contiguous()
                # Hybrid expert state (no GPU-resident experts until warmup).
                module._gpu_eids = set()
                module._gpu_slot = {}
                module._gpu_gate_up = None      # int8 [H, 2*moe_int, hidden]
                module._gpu_down = None         # int8 [H, hidden, moe_int]
                module._gpu_gu_scale = None     # fp16 [H, 2*moe_int, 1]
                module._gpu_dn_scale = None     # fp16 [H, hidden, 1]
                module._cpu_count = 0
                module._gpu_count = 0
                module._hit_log = None  # set during warmup profiling
                module._cold_worker = None  # set by start_cold_worker (Change 2)
                module._async_mode = "off"  # "off"/"sync"/"pipeline", set on start
                module._drain_after = False # True only for the last MoE layer
                module._fused_hot = config.fused_hot_experts  # Change 3a
                module._layer_idx = None    # filled in below
                module.forward = MethodType(_hybrid_experts_forward, module)

        # Tag each expert module with its decoder-layer index so the cold-expert
        # worker can index the right shared-memory weight tensor per request.
        _tag_expert_layer_indices(model)

        # Move all non-expert parameters/buffers to GPU.
        _move_non_experts_to_device(model, device)

        # Re-tie the LM head to the (now GPU-resident) input embeddings.
        model.tie_weights()
        if model.lm_head.weight.device.type != "cuda":
            model.lm_head.weight = model.get_input_embeddings().weight

        # Compile the scaffolding (attention/norms/router/dense-MLP) so it runs
        # as fused kernels (~52 ms/token eager -> target <25 ms). The custom
        # expert forward stays eager via @torch.compiler.disable.
        #
        # Compiling the WHOLE language_model fails: the one shared decoder-layer
        # code object recompiles across 30 layers x 2 mask types until Dynamo
        # hits recompile_limit and falls back (measured 61 ms, WORSE than eager).
        # Instead compile each decoder layer as its own unit — each gets a stable
        # compile context with exactly one clean internal break (the expert call),
        # compiled once and replayed every decode step.
        if config.compile_model:
            _compile_decoder_layers(model)

        obj = cls(model, arch, config, device, dtype)
        return obj

    def warmup(self, tokenizer, prompt=None, tokens=24, hot_per_layer=None):
        """Profile expert routing on a sample prompt, then promote the hottest
        experts of each layer to the GPU (computed there, no transfer at decode).

        hot_per_layer: number of experts to keep on GPU per layer. Defaults to
        config.gpu_hot_experts_per_layer.
        """
        if hot_per_layer is None:
            hot_per_layer = self.config.gpu_hot_experts_per_layer
        if hot_per_layer <= 0:
            return

        prompt = prompt or "Write a detailed, varied essay covering science, history, and art."
        ids = tokenizer.encode(prompt, return_tensors="pt").to(self.device)

        # Enable hit logging
        import collections
        expert_mods = [m for m in self.model.modules()
                       if type(m).__name__ == "Gemma4TextExperts"]
        for m in expert_mods:
            m._hit_log = collections.Counter()

        with torch.inference_mode():
            self.model.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids),
                max_new_tokens=tokens, do_sample=False,
            )

        # Promote hottest experts per layer to GPU.
        for m in expert_mods:
            log = m._hit_log
            m._hit_log = None
            if not log:
                continue
            hot = [eid for eid, _ in log.most_common(hot_per_layer)]
            with torch.no_grad():
                gu = torch.stack([m.gate_up_proj[e] for e in hot]).float()  # [H,2I,hidden]
                dn = torch.stack([m.down_proj[e] for e in hot]).float()     # [H,hidden,I]
                # Per-output-row symmetric int8 quantization.
                gu_scale = gu.abs().amax(dim=-1, keepdim=True) / 127.0
                dn_scale = dn.abs().amax(dim=-1, keepdim=True) / 127.0
                gu_q = (gu / gu_scale).round().clamp(-127, 127).to(torch.int8)
                dn_q = (dn / dn_scale).round().clamp(-127, 127).to(torch.int8)
            m._gpu_gate_up = gu_q.to(self.device)
            m._gpu_down = dn_q.to(self.device)
            m._gpu_gu_scale = gu_scale.to(torch.float16).to(self.device)
            m._gpu_dn_scale = dn_scale.to(torch.float16).to(self.device)
            m._gpu_eids = set(hot)
            m._gpu_slot = {eid: i for i, eid in enumerate(hot)}

        # Warmup profiled routing via model.generate(), which uses a growing
        # DynamicCache and leaves ~30+ stale compiled-graph variants (one per
        # `len(cache.layers)` value) in Dynamo's per-layer cache. At decode every
        # layer call would then LINEARLY scan all those dead guards before hitting
        # the live StaticCache variant — measured to HALVE compiled decode
        # (3.3 vs 7.7 tok/s). Reset so decode recompiles cleanly on the static
        # single-token shape, with no stale variants to scan.
        if self.config.compile_model:
            torch._dynamo.reset()

        # Spawn the cold-expert worker (no-op unless async_experts is enabled).
        # Done after hot-expert promotion so the shared-memory cold weights are
        # already in their final bf16 layout.
        self.start_cold_worker()

    def expert_stats(self) -> dict:
        """Aggregate CPU/GPU expert-compute counts across all expert modules."""
        cpu = 0
        gpu = 0
        for module in self.model.modules():
            if hasattr(module, "_cpu_count"):
                cpu += module._cpu_count
                gpu += module._gpu_count
        total = cpu + gpu
        return {
            "cpu_expert_runs": cpu,
            "gpu_expert_runs": gpu,
            "gpu_fraction": gpu / total if total else 0.0,
        }

    def reset_expert_caches(self):
        for module in self.model.modules():
            if hasattr(module, "_cpu_count"):
                module._cpu_count = 0
                module._gpu_count = 0

    @torch.inference_mode()
    def generate(self, input_ids, max_new_tokens=128, temperature=0.7, top_p=0.9, **kwargs):
        # When the decoder layers are compiled, decode through our own
        # StaticCache loop (see _generate_static). HF generate() instead grows a
        # DynamicCache — its changing K/V seqlen recompiles the per-layer graphs
        # every step and decode collapses to <1 tok/s; routing it through
        # cache_implementation="static" then collides with HF's own CUDA-graph
        # auto-compile (KV-cache aliasing crash). The manual loop holds fixed
        # single-token shapes so each compiled layer graph is captured once and
        # replayed — verified bit-exact vs the dynamic-cache reference.
        if self.config.compile_model:
            return self._generate_static(input_ids, max_new_tokens, temperature, top_p)

        attention_mask = torch.ones_like(input_ids)
        do_sample = temperature > 0
        out = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=top_p if do_sample else None,
        )
        return out[0, input_ids.size(1):].tolist()

    @torch.inference_mode()
    def _generate_static(self, input_ids, max_new_tokens, temperature, top_p):
        """Greedy/sampling decode over a fixed-size StaticCache.

        The compiled-decode production path. Fixed single-token forward shapes
        keep the per-layer compiled graphs replay-only (no per-step recompiles).
        """
        from transformers import StaticCache

        device = self.device
        eos_id = getattr(self.model.config.get_text_config(), "eos_token_id", None)
        if isinstance(eos_id, (list, tuple)):
            eos_set = set(eos_id)
        elif eos_id is not None:
            eos_set = {eos_id}
        else:
            eos_set = set()

        # The StaticCache length is itself a torch.compile guard: a different
        # max_cache_len => different K/V tensor shape => full recompile (+ a stale
        # variant for every layer to scan). Bucket to a small fixed ladder so
        # repeated calls of varying length reuse one compiled graph per bucket.
        prompt_len = input_ids.size(1)
        need = prompt_len + max_new_tokens + 1
        cache_len = next((b for b in _CACHE_BUCKETS if b >= need),
                         self.config.max_context_length)
        cache = StaticCache(config=self.model.config.get_text_config(),
                            max_cache_len=cache_len)

        def pick(logits):
            if temperature and temperature > 0:
                probs = torch.softmax(logits / temperature, dim=-1)
                # nucleus (top-p) filter
                sp, si = torch.sort(probs, descending=True)
                cdf = sp.cumsum(-1)
                sp[cdf - sp > top_p] = 0.0
                sp /= sp.sum(-1, keepdim=True)
                nxt = si.gather(-1, torch.multinomial(sp, 1))
                return nxt
            return logits.argmax(-1, keepdim=True)

        out_ids = []
        pos = torch.arange(prompt_len, device=device)
        o = self.model(input_ids=input_ids, use_cache=True, past_key_values=cache,
                       cache_position=pos, logits_to_keep=1)
        cur = pick(o.logits[:, -1, :])
        out_ids.append(cur.item())
        cur_pos = prompt_len
        for _ in range(max_new_tokens - 1):
            if out_ids[-1] in eos_set:
                break
            cp = torch.tensor([cur_pos], device=device)
            o = self.model(input_ids=cur, use_cache=True, past_key_values=cache,
                           cache_position=cp, logits_to_keep=1)
            cur = pick(o.logits[:, -1, :])
            out_ids.append(cur.item())
            cur_pos += 1
        return out_ids

    @torch.inference_mode()
    def forward(self, input_ids, use_cache=True, logits_to_keep=0):
        """Single forward pass returning logits.

        logits_to_keep=1 computes logits only for the final position — essential
        for long-prompt prefill, since materializing the full [seq, 262k-vocab]
        logit tensor otherwise OOMs the 8 GB GPU past ~700 tokens.
        """
        attention_mask = torch.ones_like(input_ids)
        out = self.model(input_ids=input_ids, attention_mask=attention_mask,
                         use_cache=use_cache, logits_to_keep=logits_to_keep)
        return out.logits


def _compile_decoder_layers(model):
    """torch.compile each Gemma4TextDecoderLayer individually.

    Per-layer compilation (vs compiling the whole language_model) gives each
    layer its own Dynamo cache entry, so the single internal graph break at the
    @torch.compiler.disable'd expert call is compiled once per layer and replayed
    — instead of one shared layer frame recompiling 30x and blowing the limit.

    Each layer's input shape is static at decode ([1, 1, hidden]); the only
    dynamic thing (token->expert grouping) lives behind the disabled expert
    forward, so no recompile storm.
    """
    text_model = model.model.language_model
    layers = text_model.layers
    # All 30 layers share one forward code object. During prefill the KV cache
    # fills 0->30 layers, so that single code object sees ~30 distinct
    # `len(cache.layers)` guard values and blows the default recompile_limit (8),
    # falling back to eager PERMANENTLY (measured ~51 ms, no win). At steady-state
    # decode every layer sees len==30 — one stable variant. So raise the limit
    # above the transient count: all prefill variants + the steady-state graph get
    # cached once, then replayed every decode step.
    # Sliding (head_dim 256) vs global (512) layers add a 2nd stable shape class
    # on top of the ~30 transient cache-length variants, so headroom of 128 keeps
    # every steady-state variant cached instead of evicting to eager.
    torch._dynamo.config.recompile_limit = max(
        getattr(torch._dynamo.config, "recompile_limit", 8), 128)
    for i in range(len(layers)):
        layers[i] = torch.compile(layers[i])


def _tag_expert_layer_indices(model):
    """Record each Gemma4TextExperts module's decoder-layer index.

    The cold-expert worker holds one shared-memory weight tensor per layer; a
    request must say which layer it is so the worker indexes the right tensor.
    We read the index off the owning decoder layer rather than relying on module
    iteration order.
    """
    layers = model.model.language_model.layers
    for i in range(len(layers)):
        layer = layers[i]
        experts = getattr(layer, "experts", None)
        if experts is not None and hasattr(experts, "_layer_idx"):
            experts._layer_idx = i


def _drop_unused_multimodal(model):
    """Remove vision/audio towers not needed for text-only inference.

    Frees ~1 GB that would otherwise land on the GPU. Replaces the submodules
    with empty Identity modules so attribute access still succeeds.
    """
    inner = model.model  # Gemma4Model
    for attr in ("vision_tower", "embed_vision", "audio_tower", "embed_audio",
                 "multi_modal_projector"):
        if hasattr(inner, attr) and getattr(inner, attr) is not None:
            setattr(inner, attr, torch.nn.Identity())


def _move_non_experts_to_device(model, device):
    """Move every parameter/buffer to `device` except packed expert tensors.

    Expert tensors are identified by the substring ".experts." in their
    fully-qualified parameter name and are left pinned on CPU.
    """
    # Move parameters
    for name, param in model.named_parameters(recurse=True):
        if EXPERT_MARKER in name:
            continue
        if param.device.type != "cuda":
            _set_module_tensor(model, name, param.data.to(device), is_param=True)

    # Move buffers (rotary caches, etc.)
    for name, buf in model.named_buffers(recurse=True):
        if EXPERT_MARKER in name:
            continue
        if buf.device.type != "cuda":
            _set_module_tensor(model, name, buf.to(device), is_param=False)


def _set_module_tensor(model, qualified_name, tensor, is_param):
    """Assign a tensor to model by its dotted name."""
    parts = qualified_name.split(".")
    submod = model
    for p in parts[:-1]:
        submod = getattr(submod, p)
    leaf = parts[-1]
    if is_param:
        setattr(submod, leaf, torch.nn.Parameter(tensor, requires_grad=False))
    else:
        setattr(submod, leaf, tensor)
