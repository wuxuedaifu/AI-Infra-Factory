---
title: "Serving DeepSeek-V4.1-Flash on 8× A100 PCIe without NVLink: a deep dive into what limits it and what helped"
date: 2026-12-31
---

*Field notes, 2026-12-31. vLLM 0.35.0, DeepSeek-V4.1-Flash-1214 (475 GB checkpoint), 8× A100 80GB PCIe Gen3. Every number is measured unless it is marked as an estimate; estimates come with the model that produced them.*

Most public material on serving large MoE models assumes H100/H200 nodes with NVLink. A lot of real capacity is something else: A100 80GB **PCIe** cards in ordinary servers, often inside VMs, with **no GPU peer-to-peer (P2P)**. On such machines the standard advice ("use TP8", "enable custom all-reduce", "use FP8") is either impossible or does nothing.

This is a long, technical write-up of bringing up DeepSeek-V4.1-Flash on that hardware:

- the topology and a cost model for communication on it (§1);
- the parts of the model that decide how it can be deployed (§2);
- why exactly one parallel layout works, derived from the model's KV-sharing structure (§3);
- three vLLM bugs, with the actual patches and why the trickiest one is mathematically exact (§4);
- the configuration, flag by flag (§5), and how we measured (§6);
- a performance breakdown with cost models for prefill, DSpark and MoE decode (§7–§8);
- what did not help (§9);
- prefix caching and KV capacity in numbers (§10);
- an INT8-compressed all-reduce: algorithm, Triton kernels, error analysis, benchmarks, and an upstream PR (§11);
- operations notes and a checklist (§12–§13).

## TL;DR

| | |
|---|---|
| Hardware | 8× A100 80GB PCIe Gen3, all GPU pairs `PHB`, **no P2P**; NCCL all-reduce **3.15 GB/s** bus bandwidth |
| Layout | **TP4 × PP2, cut at layer 20**: the only layout that runs DSpark on 8 A100s; stock vLLM 0.35/0.36 needs 3 fixes |
| Decode | 111 tok/s single user (DSpark 2.41–2.64 tokens/step); 224 tok/s total at 16 users; 11–12 ms/token even at 512K context |
| Prefill | flat **~2.7K tok/s** from 8K to 512K; 512K cold TTFT 193 s, cached 3.3 s |
| Quality | GSM8K 99.0, image QA 23/23, tool calls 133/140, needle found 32K–512K |
| Helped | prefix caching used correctly (9.9 s → 0.32 s at 27K); INT8-compressed all-reduce (1.44–1.70× faster collective, 1.31–1.33× faster cold prefill, accuracy unchanged), [vllm#79119](https://github.com/vllm-project/vllm/pull/79119) |
| Didn't help | NCCL env tuning, kernel work, TP8, PP4/PP8, FP8 KV cache, a second replica |

---

## 1. Topology, and a cost model for communication

```
$ nvidia-smi topo -m        # every GPU pair: PHB  (path through the PCIe host bridge)
$ nvidia-smi topo -p2p r    # every GPU pair: CNS  (chipset not supported) → no P2P
```

Without P2P, a GPU-to-GPU copy is two DMA transfers through host memory: device → pinned host buffer → device. Measured on an identical local host:

| Measurement | Value |
|---|---|
| Host ↔ device copy, one GPU alone | ~7.3 GB/s |
| Same, all GPUs at once (shared upstream link) | ~11.5 GB/s total |
| NCCL `all_reduce` bus bandwidth, 4 ranks | **~3.15 GB/s** |

**Cost model.** For a ring all-reduce of S bytes over N ranks, each rank sends and receives 2(N−1)/N · S bytes. NCCL reports *bus bandwidth* = algorithm bandwidth × 2(N−1)/N, so for N = 4:

```
algbw = busbw / (2·3/4) = 3.15 / 1.5 ≈ 2.1 GB/s
T(S)  ≈ S / algbw
```

An 80 MB all-reduce therefore takes ~38 ms. Every number in §7 builds on this.

Other consequences of the topology:

- **vLLM custom all-reduce is unavailable.** Its SM80 two-shot kernel reads peers' buffers directly and needs full P2P. vLLM falls back to NCCL; `--disable-custom-all-reduce` just makes that explicit. FlashInfer's all-reduce is not supported at world size 4 either.
- **PP hand-offs also go through NCCL** (the log says "PP GPUs are not all directly connected").
- **GPU order and NUMA don't matter.** The VM reports CPU affinity 0–63 and NUMA −1 for every GPU, and all paths are identical. Side effect: vLLM auto-binds workers with `numactl --cpunodebind=0 --preferred=0`, so on such a VM every worker lands on node 0.

## 2. The model, from a serving point of view

| Component | Detail | Deployment consequence |
|---|---|---|
| Text model | 40 layers, hidden 5120, 64 query heads / 1 KV head (MLA-style, head_dim 512) | One TP all-reduce per layer of 10 KB/token (5120 × BF16) |
| MoE | 384 routed experts (top-6) + 1 shared; experts in FP4 | No native FP4/FP8 on A100: experts run weight-only on Marlin. At TP4 each rank gets 576 columns of the 2304-wide experts, no padding |
| Dense layers | FP8, 32×32 blocks, ue8m0 scales | Dequantized to BF16 at load for cuBLAS; an FP8 GEMV handles decode up to 24 rows |
| Attention | Compressed sparse attention. Compression ratio 0 for layers 0–1, 2 for 2–19, 1 for 20–39. KV sources: layers 2, 8, 14, 20; index sources: 2, 8, 14, 20, 24, 28, 32, 36 | Prefill cost stays linear in length; KV sharing constrains PP cuts (§3) |
| Decoder replay | Layers 21–39 reuse layer 20's KV; in prefill they run a bounded "replay" over only the last 128 tokens | Source of bug 3 (§4) |
| mHC | 4 hidden streams mixed by `pre_mix` / `post_mix` / `res_mix` matrices | CuTe DSL kernels on SM80 |
| Engram | n-gram lookup tables at layers 1 and 14, ~384M rows × 256 FP8 each (~94 GB) | Kept TP-sharded in pinned host RAM: 23.6 GiB per rank per table, ~190 GB on PP stage 0 |
| DSpark drafter | `mtp.0-2.*` in the same checkpoint: 3 layers, 128 experts top-3; reads target layers 37–39; no embedding or LM head of its own | Must run on the last PP stage; aliases the target embedding (bug 2) |
| Vision | 32-layer vision tower | Images add ~0.5 s TTFT |

On SM80 there is no DeepGEMM and no FlashMLA (both SM90+). vLLM 0.35 runs its own `AMPERE_SPARSE_MLA_DSV41` kernels and stores KV in DeepSeek's 4-bit `nvfp4_ds_mla` format. Passing `--attention-backend` raises an error for this model.

## 3. Why exactly one parallel layout works

**Memory first.** At TP4 over 8 GPUs, weights take 37.75 GiB per GPU on PP stage 0 and 40.14 GiB on stage 1. One replica fills the node; a second replica does not fit.

**The KV-sharing constraint.** Layers reuse the KV and indexer caches of earlier source layers (2, 8, 14, 20 and the index sources). If a pipeline cut puts a layer and its source on different stages, vLLM needs a *cross-stage cache relay*. In vLLM 0.35 (`models/deepseek_v41/nvidia/model.py`, around line 869) the relay:

1. forbids speculative decoding, so DSpark is impossible with it;
2. requires the packed FlashMLA or MegaAttn cache classes, which exist only on SM90+. On A100 it refuses to start **even without** speculative decoding:

```
NotImplementedError: ... cross-stage cache relay requires packed FlashMLA caches ... without ... speculative decoding
```

So on A100 only *relay-free* cuts work: points where no later layer depends on an earlier stage's cache. Those are after layers 1, 2, 8, 14 and 20.

| Layout | Outcome |
|---|---|
| PP4 / PP8 (any cut) | needs the relay at some cut → does not start |
| TP2 × PP4 at relay-free cuts (0–7 / 8–13 / 14–19 / 20–39) | last stage: 20 layers + drafter ≈ 80 GiB per GPU at TP2 → does not fit |
| TP8 + DSpark | runs on stock vLLM; 8-rank all-reduce on the same link: algbw ≈ busbw / (2·7/8); with a measured ~3 GB/s busbw that is ~1.7 GB/s vs 2.1 GB/s at TP4, so prefill ~20% slower (estimate, not tested) |
| **TP4 × PP2, cut at layer 20** | relay-free; drafter inputs 37–39 on the last stage → **works after three fixes** |

## 4. Three bugs, with patches

All three reproduce on stock 0.35.0; the 0.36.0 sdist contains the same code.

### Bug 1: DSpark refuses pipeline parallelism

```
DeepseekV41ForCausalLM does not support dspark with pipeline parallelism
```

DSpark (like EAGLE-3) feeds the drafter with *auxiliary hidden states* captured at target layers 37–39. vLLM only allows that under PP if the model declares `supports_aux_hidden_states_over_pp`; the V4.1 model never did. Declaring it blindly would be wrong for layouts where an aux layer sits on an earlier stage (nothing relays it), so the patch declares support and refuses the unsupported layouts:

```python
class DeepseekV4Model(nn.Module, EagleModelMixin):
    supports_aux_hidden_states_over_pp = True

    def _set_aux_hidden_state_layers(self, layers):
        super()._set_aux_hidden_state_layers(layers)
        pp = get_pp_group()
        if pp.world_size < 2:
            return
        # Layer idx captures the *entry* stream of idx (the output of idx-1), so on
        # the last stage it must be strictly after the stage's first layer.
        if pp.is_last_rank:
            bad = [i for i in self.aux_hidden_state_layers if i <= self.start_layer]
        else:
            bad = [i for i in self.aux_hidden_state_layers if i <= self.end_layer]
        if bad:
            raise NotImplementedError(f"aux layers {bad} are not on the last PP stage ...")
```

### Bug 2: the drafter has no embedding on the last stage

```
DSparkDeepseekV4ForCausalLM needs the target input embedding, but it is unavailable on this PP stage
```

The drafter shares the target's `embed.weight`. Under PP the embedding exists only on stage 0 (other stages hold a `PPMissingLayer`), while the drafter runs on the last stage. The drafter is built inside `single_pp_stage()`, so `get_pp_group()` reports one rank; `in_single_pp_stage()` reveals that the real PP size is > 1. In that case the drafter loads its own copy from the checkpoint:

```python
self.loads_own_embed = in_single_pp_stage()
if self.loads_own_embed:
    self.has_own_embed_tokens = True
...
for name, loaded_weight in weights:
    if name == "embed.weight":
        if self.loads_own_embed:
            param = params_dict["model.embed_tokens.weight"]
            getattr(param, "weight_loader", default_weight_loader)(param, loaded_weight)
            loaded_params.add("model.embed_tokens.weight")
        continue
```

Cost: one TP-sharded embedding on the last stage.

### Bug 3: PP2 crashes even without speculative decoding

```
AssertionError  (in DeepseekV4Model._run_layers)
```

The forward pass runs `range(start_layer, decoder_replay_start)` normally, then the replay layers. With the cut at 20, stage 1 has `start_layer == decoder_replay_start == 20`, so the first range is empty and `_run_layers` asserts. Skipping the call is not enough: the replay layers expect the *unfinished output of a previous layer* (`hidden_states`, `post_mix`, `res_mix`, `residual`), not the stage input.

mHC finishes a layer by updating the 4-stream residual as

```
residual' = post_mix · x + res_mix · residual
```

so choosing **x = 0, post_mix = 0, res_mix = I** gives `residual' = residual`, which is exactly the incoming stream. The replay layer then sees the same input as a stage's first layer does:

```python
if self.start_layer == self.decoder_replay_start:
    residual = hidden_states                       # incoming [rows, hc_mult, hidden] stream
    hidden_states = residual.new_zeros((rows, hidden))
    post_mix = torch.zeros((rows, hc_mult, 1), dtype=torch.float32, device=dev)
    res_mix = torch.eye(hc_mult, dtype=torch.float32, device=dev).expand(rows, hc_mult, hc_mult).contiguous()
else:
    hidden_states, residual, post_mix, res_mix, pre_mix = self._run_layers(...)
```

Multiplying by an exact 0 and an exact identity is exact in floating point, but the mHC kernels are fused, so we checked the real kernels rather than the algebra: a kernel-level test compares this path with the normal one across token counts, and it is **bit-exact** on SM80.

### Testing without 8 GPUs and 475 GB of weights

A shrunken config (16 experts, `engram_num_embeddings` reduced; Engram needs the sum of its 24 hash-head primes ≤ the table size) runs with `--load-format dummy` on 2 local A100s at TP1 × PP2 and reproduces all three failures. One trap: with random weights this model's greedy outputs are **not reproducible run to run** (two stock runs differed in 17 of 18 sequences), so token comparisons prove nothing. Validate numerics with kernel-level tests.

Upstream has related work in flight ([#63619](https://github.com/vllm-project/vllm/pull/63619), [#72986](https://github.com/vllm-project/vllm/pull/72986)); we posted the A100 verification on both.

## 5. Configuration, flag by flag

```
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
vllm serve /model/deepseek-v4.1-flash-1214 --trust-remote-code \
  --tensor-parallel-size 4 --pipeline-parallel-size 2 \
  --tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 \
  --enable-auto-tool-choice --reasoning-parser deepseek_v41 \
  --speculative-config '{"method":"dspark","num_speculative_tokens":4,
      "num_speculative_tokens_per_batch_size":[[1,8,4],[9,32,3],[33,128,2]],
      "draft_sample_method":"probabilistic","rejection_sample_method":"block",
      "enable_adaptive_verification":false}' \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
  --max-num-batched-tokens 8192 --gpu-memory-utilization 0.94 \
  --max-num-seqs 128 --max-model-len 1048576 \
  --safetensors-load-strategy lazy \
  --compilation-config '{"mode":"none","cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --disable-custom-all-reduce
```

| Flag | Reason |
|---|---|
| `expandable_segments:True` | Reduces fragmentation with the many differently sized activations of chunked prefill + spec decode |
| `num_speculative_tokens_per_batch_size` | K = 4 drafts at 1–8 running requests, 3 at 9–32, 2 at 33–128 (§8 explains why) |
| `enable_adaptive_verification: false` | Not supported with PP > 1 |
| `--engram-config cpu_offload` | Engram tables in pinned host RAM, TP-sharded; `peer_group_*` options need TP1 PP1 |
| `--max-num-batched-tokens 8192` | Prefill chunk. Prefill time is linear in tokens, so larger chunks don't speed it up; smaller chunks shorten decode stalls (§8) |
| `cudagraph_mode FULL_DECODE_ONLY` | Decode steps run as full CUDA graphs (128 sizes, ~30 s to capture, 1.5–2 GiB). For this model vLLM auto-enables breakable CUDA graphs and forces compile mode NONE regardless |
| `--disable-custom-all-reduce` | Explicit NCCL fallback (no P2P) |
| *no* `--enable-prefix-caching` | Already on by default in vLLM 0.35 |
| *no* `--kv-cache-dtype` | KV is already 4-bit `nvfp4_ds_mla`; FP8 would be *larger* |
| `--gpu-memory-utilization 0.94` | vLLM 0.35's extensible KV cache sizes itself after warm-up; values below 1.0 only shrink KV |

Inert settings found in public guides: `VLLM_USE_V2_MODEL_RUNNER=1` only logs a warning in 0.35 (V1 is gone), and `--additional-config` keys like `enable_fused_mc2`, `enable_flashcomm1`, `enable_shared_expert_dp` do not exist in vLLM 0.35 (they look like vllm-ascend options).

## 6. How we measured

- **Client:** closed loop (each user sends the next request when the previous one finishes), through the production gateway; warm-up excluded; greedy decoding; at most 16 concurrent users to keep production load light. TTFT includes ~0.13 s of gateway and network.
- **Workloads:** chat = 1,024 input / 256 output tokens; vision = 256 text tokens + one unique 1024×1024 image; long prompts = one request at a time, needle at 35% depth, thinking off.
- **Metrics:** TTFT, TPOT (decode time per output token), ITL (gap between streamed chunks), per-user decode speed, and DSpark acceptance from vLLM's Prometheus counters (`spec_decode_num_accepted_tokens_total / spec_decode_num_draft_tokens_total`), sampled before and after each run.
- **Quality:** GSM8K (300 questions), an image QA set (23 questions: counting, OCR, colours, positions, charts, two-image comparison), a 140-case tool-calling suite, needles from 4K to 512K.
- **Noise:** one run per point; differences under ~5% are noise.

## 7. Baseline results

| Workload | Users | Output tok/s | Per-user tok/s | TTFT p50 / p95 | TPOT p50 / p99 | ITL p99 | Tokens/step |
|---|---|---|---|---|---|---|---|
| Chat | 1 | 89 | 110.9 | 0.51 / 0.56 s | 9.0 / 13.5 ms | 25 ms | 2.46 |
| Chat | 4 | 124 | 34.8 | 0.57 / 0.65 s | 28.8 / 38.7 ms | 539 ms | 2.49 |
| Chat | 16 | 224 | 15.3 | 0.69 / 1.17 s | 65.3 / 99.0 ms | 632 ms | 2.41 |
| 8K prompt | 1 | 47 | 112.7 | 3.11 / 3.67 s | 8.9 / 14.1 ms | 25 ms | 2.42 |
| Image | 1 | 77 | 113.6 | 1.00 / 1.02 s | 8.8 / 12.7 ms | 27 ms | 2.47 |
| Image | 4 | 107 | 30.8 | 1.07 / 1.89 s | 32.5 / 40.6 ms | 971 ms | 2.64 |
| Image | 16 | 172 | 11.8 | 1.16 / 2.06 s | 84.5 / 130.1 ms | 1,015 ms | 2.50 |

Per-user speed counts decode only; total throughput also includes TTFT, which is why one user shows 111 per user but 89 total.

| Prompt | Cold TTFT | Prefill tok/s | Needle | Cached-repeat TTFT | TPOT at that context |
|---|---|---|---|---|---|
| 32K | 11.7 s | 2,735 | found | 0.37 s | 11.3 ms |
| 128K | 46.5 s | 2,752 | found | 0.86 s | 12.2 ms |
| 256K | 93.6 s | 2,736 | found | 1.63 s | 11.5 ms |
| 512K | 192.6 s | 2,658 | found | 3.31 s | 10.7 ms |

Prefill throughput is flat over a 16× range of lengths, and decode at 512K is as fast as at 32K: the compressed sparse attention keeps attention cost from growing quadratically. **Long-prompt latency is entirely a prefill-throughput problem.**

## 8. Where the time goes: three cost models

### 8.1 Prefill: compute plus one all-reduce per layer

For one 8,192-token chunk:

```
bytes per all-reduce   = 8192 tokens × 5120 × 2 B   = 80 MB
time per all-reduce    ≈ 80 MB / 2.1 GB/s           ≈ 38 ms
all-reduces per chunk  ≈ 40 (one per layer)         ≈ 1.5 s
measured chunk time    = 8192 / 2,750 tok/s         = 2.98 s
```

By this model all-reduce is **about half** of prefill; the other half is GEMMs, Marlin MoE and attention. (Our first estimate counted two all-reduces per layer, 80 per chunk ≈ 3.05 s, and concluded that prefill was almost entirely communication. A closer count corrected it. The production pod has not been profiled, so treat the split as an estimate.)

Amdahl's law then bounds any communication fix: if a fraction *f* ≈ 0.5 of the time speeds up by a factor *s*, the total speedup is 1 / ((1−f) + f/s). With *s* = 1.6–1.7 that gives **1.23–1.26×**; even an infinitely fast link gives only 2×.

### 8.2 DSpark: why 2.46 tokens per step, and why K should shrink with load

Measured acceptance by draft position (probability that draft *i* is accepted, given all previous ones were): **0.72 / 0.38 / 0.25 / 0.12**. The expected tokens per verify step is one bonus token plus the accepted drafts:

```
E[tokens/step] = 1 + 0.72 + 0.38 + 0.25 + 0.12 = 2.47      (measured: 2.46)
```

Each extra draft costs a full extra token in the verify pass (MoE work, attention, all-reduce bytes), but the 4th draft contributes only 0.12 tokens. When the GPUs are idle (1–8 users) that extra work is almost free, so K = 4 pays. Under load every verify token competes with other users' tokens, so K = 3 at 9–32 and K = 2 at 33–128. The log confirms the schedule is active under PP2: average K 4.00 at 1 and 4 users, 3.39–3.54 at 16.

Single-user step time is ~22 ms (TPOT 9.0 ms × 2.46 tokens).

### 8.3 Decode under concurrency: MoE expert coverage

At 4 users the step time grows to ~72 ms, and throughput only rises from 89 to 224 tok/s between 1 and 16 users. Two causes:

**1. Prefill stalls (~19% at 4 users).** A 1,024-token prefill takes ~0.37 s, and every streaming user waits for it (ITL p99 0.54 s at 4 users, ~1 s with images).

**2. MoE weight reads.** Decode is memory-bound, so its cost is roughly the expert weights it has to read. With T tokens in a step and top-6 routing over 384 experts, and assuming roughly uniform routing, the expected number of distinct experts touched is

```
E[experts] = 384 · (1 − (1 − 6/384)^T)
```

| Step | Tokens T | Distinct experts | vs 1 user |
|---|---|---|---|
| 1 user, K = 4 | 5 | ~29 | 1× |
| 4 users, K = 4 | 20 | ~104 | ~3.6× |
| 16 users, K ≈ 3.4 | ~70 | ~256 | ~8.8× |

At 4 users each layer reads ~3.6× more expert bytes than at 1 user, and by 16 users two thirds of all experts are touched every step. Real routing is not uniform, so this is an approximation, but it explains the shape of the curve: batching helps much less for a 384-expert MoE than for a dense model until all experts are already being read.

**Mitigation for stalls:** a smaller prefill chunk (`--max-num-batched-tokens 4096`) halves each stall (~1.5 s instead of ~3 s per long-prompt chunk) without changing total prefill time. Not yet A/B tested.

## 9. What didn't help

| Tried | Result and reason |
|---|---|
| NCCL environment sweep (the usual NCCL env variables) | nothing beat the defaults: the PCIe/host path is the limit, not NCCL's choices |
| Kernel profiling: cuBLAS GEMMs, Marlin MoE, sparse-MLA attention, mHC, Engram lookups | no kernel obviously slow; no kernel work worth doing on A100 |
| Custom all-reduce / FlashInfer all-reduce | need P2P / unsupported at world size 4 |
| PP4, PP8, TP2 × PP4 | don't start / don't fit (§3) |
| Second replica on the node | weights take 38–40 GiB per GPU over all 8 |
| FP8 KV cache | KV is already 4-bit |
| Cross-layer KV-sharing research (e.g. LastKV) | shrinks KV, not prefill compute; needs retraining; attention stays O(n²) for dense models; not a TTFT fix |

## 10. Prefix caching and KV capacity

### 10.1 How the cache decides

vLLM's prefix cache hashes the prompt in fixed-size blocks, and each block's hash includes the previous block's hash. A block is reused only if **every token before it** is identical. Changing one early token invalidates everything after it.

Measured with a ~27K-token document, two requests each:

| Pattern | 1st request | 2nd request |
|---|---|---|
| Document first, question after | 9.97 s | **0.33 s** |
| Multi-turn chat resending history unchanged | 9.83 s | **0.32 s**, 0.32 s |
| Question first, document after | 9.86 s | 9.95 s (miss) |
| Timestamp in the system prompt | 9.95 s | 9.84 s (miss) |

### 10.2 Long prompts in agent loops are incremental

A harness grows the prompt turn by turn, so each turn prefills only its new tokens:

```
TTFT(turn) ≈ T_hit(context) + new_tokens / prefill_rate
```

Here `prefill_rate` does not fall with context (§7), and `T_hit` at 512K is 3.3 s (measured full-hit repeat). Estimated TTFT per turn at 512K context: **+1K tokens ≈ 3.5–4 s, +5K ≈ 5 s, +20K ≈ 10 s**, not 193 s. The cold number returns only on a miss: the harness rewrites earlier context (compaction, truncated tool output), the session is evicted, or a request lands on another replica without sticky routing. Caching does not reduce the total GPU work of a session; it spreads it over turns.

### 10.3 Capacity

From the startup log: KV memory is 31.0 GiB per GPU on PP stage 0 and 16.4 GiB on stage 1 (~190 GiB in total), and vLLM reports **23.9 M tokens**, i.e. 22.8 concurrent 1M-token requests:

```
190 GiB / 23.9 M tokens ≈ 8.5 KB per token (all 8 GPUs)
512K session            ≈ 4.2 GiB  →  ~45 fully cached 512K sessions
```

Prefill throughput runs out first: an agent that adds ~5K tokens per minute needs ~83 tok/s of prefill, so ~2,700 / 83 ≈ **30 active users** saturate it (estimate). Host RAM is not a free KV tier: Engram already pins ~190 GB of 503 GB.

`--max-model-len` caps prompt + output per request and reserves nothing per request (paged KV), so lowering it adds no concurrency. Keeping 1M is fine for incremental sessions; the real risk is a one-shot 1M paste that holds prefill for 5–7 minutes, which is a gateway policy question.

## 11. INT8-compressed all-reduce

### 11.1 Algorithm

A two-shot all-reduce in the style of ROCm's QuickReduce, on top of vLLM's PyNccl wrapper:

```
input x (BF16, n values) on each of N ranks
1. quant_pack:   split x into N chunks; per 32-value block: s = max|x|/127, q = round(x/s) ∈ [-127,127]
                 pack each chunk as [C int8 values][C/32 FP32 scales]
2. all_to_all:   rank i receives chunk i from every rank          (the reduce-scatter step)
3. sum_requant:  dequantize N copies of chunk i, sum in FP32, requantize (new scales)
4. all_gather:   every rank receives every reduced chunk
5. dequant:      unpack and dequantize to BF16
```

### 11.2 Bytes on the wire

```
BF16:  2 bytes/value
INT8:  1 byte + 4 bytes / 32 values = 1.125 bytes/value   → 0.5625 × BF16
```

Phases 2 and 4 each move (N−1)/N of the packed tensor per rank, the same volume as the reduce-scatter and all-gather phases of a ring all-reduce, so the 0.56× carries over directly to time on a bandwidth-bound link.

### 11.3 Kernels

Three fused Triton kernels, each one pass over memory. The sum-and-requantize step is the core:

```python
@triton.jit
def _sum_requant_kernel(q_in, s_in, q_out, s_out, world_size, blocks_per_chunk,
                        chunk_bytes, BLOCK: tl.constexpr, NB: tl.constexpr):
    local_b = tl.program_id(0) * NB + tl.arange(0, NB)       # NB blocks of 32 values
    mask = local_b < blocks_per_chunk
    cols = tl.arange(0, BLOCK)[None, :]
    acc = tl.zeros((NB, BLOCK), dtype=tl.float32)
    for w in range(world_size):                               # one packed chunk per peer
        q = tl.load(q_in + w * chunk_bytes + local_b[:, None] * BLOCK + cols,
                    mask=mask[:, None], other=0).to(tl.float32)
        scale_off = (w * chunk_bytes + blocks_per_chunk * BLOCK) // 4 + local_b
        acc += q * tl.load(s_in + scale_off, mask=mask, other=0.0)[:, None]
    scale = tl.maximum(tl.max(tl.abs(acc), axis=1), 1e-30) / 127.0
    q = _round_clamp_int8(acc / scale[:, None])
    tl.store(q_out + local_b[:, None] * BLOCK + cols, q, mask=mask[:, None])
    tl.store(s_out + (blocks_per_chunk * BLOCK) // 4 + local_b, scale, mask=mask)
```

The host side is a few lines:

```python
def nccl_quant_all_reduce(inp, pynccl_comm):
    world_size = pynccl_comm.world_size
    x = inp.contiguous().view(-1)
    blocks_per_chunk, _ = packed_layout(x.numel(), world_size)
    send = quant_pack(x, world_size)
    recv = torch.empty_like(send)
    pynccl_comm.all_to_all_single(recv, send, [1] * world_size, [1] * world_size)
    mine = sum_requant(recv, blocks_per_chunk)
    gathered = torch.empty_like(send)
    pynccl_comm.all_gather(gathered, mine)
    return dequant_unpack(gathered, x.numel(), inp.dtype).view(inp.shape)
```

It is hooked into `CudaCommunicator.all_reduce`, in the PyNccl branch:

```python
if pynccl_comm.world_size > 1 and should_use_nccl_quant_all_reduce(input_):
    return nccl_quant_all_reduce(input_, pynccl_comm)

def should_use_nccl_quant_all_reduce(inp):
    return (envs.VLLM_NCCL_QUANT_ALLREDUCE == "INT8"
            and inp.dtype in (torch.bfloat16, torch.float16)
            and inp.numel() * inp.element_size() >= envs.VLLM_NCCL_QUANT_ALLREDUCE_MIN_SIZE_KB * 1024
            and not torch.cuda.is_current_stream_capturing())
```

### 11.4 Design decisions

- **INT8 rather than FP8:** A100 has no FP8 hardware; INT8 with per-32-value scales is accurate enough (§11.5).
- **FP32 accumulation:** the sum of N dequantized chunks is exact up to FP32 rounding; quantization error enters only twice (before sending, after summing), not N times.
- **Fusion matters:** a first version made of PyTorch ops was only 1.1–1.2× faster than NCCL, because it made several extra passes over memory. The fused kernels reach 1.6–1.7×.
- **Size threshold (default 4 MiB) and never during CUDA-graph capture:** decode all-reduces are a few KB, where launch overhead dominates and compression loses (§11.6).
- **Every rank must take the same branch.** The decision depends only on dtype, size and capture state, which are identical on every rank. Anything rank-dependent (e.g. a timing-based choice) would make ranks call different collectives and deadlock NCCL.

### 11.5 Error analysis

Rounding to the nearest of 255 levels gives an error uniform in [−s/2, s/2] per value, with RMS s/√12, where s = max|x|/127 over the block. For roughly Gaussian values, the maximum of 32 samples is ~2.4σ, so

```
RMS error ≈ (2.4σ / 127) / √12 ≈ 0.55% of σ per quantization
two quantizations (send, requantize)  →  ≈ 0.55% · √2 ≈ 0.8%
```

Measured: **1.03–1.04%** relative RMS error against an FP32 all-reduce (real activations have heavier tails than a Gaussian, which raises the block max). For comparison, a plain BF16 NCCL all-reduce already has 0.18% (TP2) / 0.23% (TP3), from rounding partial sums to BF16. The error enters the residual stream once per layer, which is why the end-to-end accuracy check below matters more than the per-call number.

### 11.6 Results

**Microbenchmark** (hidden 5120, BF16, time per call):

| Tokens | MiB | TP2 NCCL | TP2 INT8 | Speedup | TP3 NCCL | TP3 INT8 | Speedup |
|---|---|---|---|---|---|---|---|
| 512 | 5 | 1.36 ms | 0.94 ms | 1.44× | 2.33 ms | 1.50 ms | 1.55× |
| 1024 | 10 | 2.74 ms | 1.86 ms | 1.48× | 4.52 ms | 2.86 ms | 1.58× |
| 2048 | 20 | 5.45 ms | 3.39 ms | 1.61× | 9.04 ms | 5.65 ms | 1.60× |
| 4096 | 40 | 10.67 ms | 6.79 ms | 1.57× | 18.24 ms | 10.70 ms | 1.70× |
| 8192 | 80 | 21.17 ms | 13.41 ms | 1.58× | 35.66 ms | 21.09 ms | 1.69× |

The speedup is below the 1/0.5625 = 1.78× byte ratio because of the three kernels and the extra synchronization, and it grows with rank count.

**End to end** on a dense 30B BF16 model (52 layers, hidden 5120), TP2, eager, greedy:

| | BF16 | INT8 on every all-reduce | INT8, default threshold |
|---|---|---|---|
| GSM8K (n=300) | 97.7% | 97.7% | – |
| MMLU-Pro (n=300) | 84.0% | 83.3% (inside the 95% CI, ±4 pts) | – |
| Needle at 32K / 131K | pass | pass | pass |
| Cold TTFT 32K | 17.2 s | 13.0 s | 13.0 s (**1.33×**) |
| Cold TTFT 131K | 71.8 s | 54.7 s | 54.6 s (**1.31×**) |
| TPOT | 93 ms | **122 ms (+31%)** | 90 ms |

The middle column is deliberately harsh (every all-reduce, decode included) to stress accuracy, and it exposes the cost of compressing tiny messages: decode got 31% slower. With the default threshold, decode is untouched and prefill keeps the full gain.

**Expected on DeepSeek-V4.1 (estimate from §8.1):** f ≈ 0.5, s ≈ 1.6–1.7 at TP4 → 1.2–1.3× faster cold prefill: 32K 11.7 → ~9–9.5 s, 128K 46.5 → ~36–38 s, 512K 192.6 → ~150–160 s; decode and DSpark unchanged. TP4 with real weights has not been measured yet.

Upstream: [vllm-project/vllm#79119](https://github.com/vllm-project/vllm/pull/79119), opt-in via `VLLM_NCCL_QUANT_ALLREDUCE=INT8` and `VLLM_NCCL_QUANT_ALLREDUCE_MIN_SIZE_KB`. It complements [#39783](https://github.com/vllm-project/vllm/pull/39783), which targets NVLink with symmetric memory. To reproduce the microbenchmark:

```
torchrun --nproc_per_node=2 benchmarks/kernels/benchmark_nccl_quant_allreduce.py
```

## 12. Operations notes

- **Weight loading:** 56–63 min per start on the production pod (an earlier pod: ~32 min, ~47 s per shard). Pre-stage the 475 GB on local NVMe or warm the page cache first.
- **Host memory:** Engram pins ~190 GB on stage 0; pinned allocations fail when free RAM is low. Page cache from the lazy weight load counts against the container's memory limit: the cgroup sat at 100% when vLLM set up the KV cache. Give the pod ≥ 300 GB and drop caches before starting.
- **Restarts are expensive** (an hour of loading), so test config changes on a canary first.
- **Security:** put authentication in front of the endpoint (gateway or `--api-key`); `/metrics` is served on the same port.

## 13. Checklist for PCIe A100 teams

1. `nvidia-smi topo -p2p r` first. Not `OK` → NCCL over host memory at a few GB/s; prefer fewer TP ranks.
2. DeepSeek-V4.1 on 8 cards with DSpark: TP4 × PP2 cut at 20 is the only layout; stock 0.35/0.36 needs the three fixes.
3. Don't spend days on NCCL environment variables or kernels.
4. Make prompts cache-friendly: stable prefix, document before question, no timestamps or request IDs early in the prompt, sticky routing across replicas.
5. No FP8 KV cache for this model; it is already 4-bit.
6. Shrink DSpark's draft length as batch size grows.
7. For long-prompt latency, use a compressed all-reduce with a size threshold; validate accuracy on your model.
8. Budget host RAM for Engram, and give the pod headroom.

## Related upstream work

- [#79119](https://github.com/vllm-project/vllm/pull/79119): opt-in INT8-compressed NCCL all-reduce for GPUs without P2P
- [#77897](https://github.com/vllm-project/vllm/pull/77897): repack FP8 MoE weights for Marlin in place (fixes a load-time OOM on A100)
- [#74542](https://github.com/vllm-project/vllm/pull/74542): default Gemma4 to FlashInfer on SM8x (up to 1.9× faster long-prompt TTFT)
- [#63619](https://github.com/vllm-project/vllm/pull/63619), [#72986](https://github.com/vllm-project/vllm/pull/72986): DSpark with pipeline parallelism (A100 verification posted)
- [Dao-AILab/flash-attention#3397](https://github.com/Dao-AILab/flash-attention/pull/3397): head_dim 512, decode tile and SplitKV for the CuTe SM80 forward

*Caveats: one run per point (±5% is noise); greedy decoding (real sampling lowers DSpark acceptance somewhat); INT8 accuracy checked on one model; the prefill split, TP4 INT8 gains, per-turn agent latency and user capacity are estimates until measured.*
