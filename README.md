# AI Infra Factory

**Learn GPUs, CUDA, distributed training and LLM inference as if they were one factory.**

[**▶ Open the site**](https://wuxuedaifu.github.io/AI-Infra-Factory/) · 68 stations · English / [中文](README.zh-CN.md)

[![The mind map of AI Infra Factory](docs/mindmap-en.png)](https://wuxuedaifu.github.io/AI-Infra-Factory/)

<table>
<tr>
<td width="33%"><img src="docs/cuda-kernel-en.gif" alt="A CUDA kernel as a work order"><br><b>Kernel = a work order</b><br>The boss (CPU) drops a work order; crews (blocks) go to workshops (SMs).</td>
<td width="33%"><img src="docs/ring-allreduce-en.gif" alt="Ring all-reduce as trucks between plants"><br><b>Ring all-reduce = a relay of trucks</b><br>Branch plants pass crates around a ring until every plant has the sum.</td>
<td width="33%"><img src="docs/pipeline-en.gif" alt="Pipeline parallelism as an assembly line"><br><b>Pipeline = an assembly line</b><br>Micro-batches fill the line; the bubble is idle stations.</td>
</tr>
</table>

## Why

AI-infrastructure ideas such as warps, ZeRO, ring all-reduce and the KV cache make sense while you read about them, and then they slip away. They are abstract, and nothing in daily life anchors them.

This site anchors every idea in one shared picture: **a factory**. The GPU is a factory, an SM is a workshop, and a warp is a row of 32 workers marching in lockstep. HBM is the central warehouse and NCCL is the logistics company. Training is making a product; inference is taking orders and delivering them. All 68 pages use the same picture, so the pieces fit together.

## What each page has

| Section | What it gives you |
|---|---|
| Factory story | One concrete scene: the problem, the trick, the cost |
| Mapping table | Factory thing → real term → why it fits |
| Animation | Step-by-step, with play / pause / step and captions |
| Real concept | Definitions, formulas and key facts at engineering depth |
| Example | Worked numbers or runnable code |
| Pitfalls + interview | Self-test with model answers |
| One-line summary | The sentence to take away |
| References | Public papers and official documentation |

Some pages also have calculators: GPU memory for a model, KV-cache size, pipeline bubble, occupancy, speculative-decoding speedup, checkpoint interval, and more.

## The 13 departments

| Department | Covers |
|---|---|
| Plant manager's office | Metrics, MFU, roofline, bottlenecks, full stack |
| Buildings & equipment | GPU architecture, memory hierarchy, Tensor Cores, number formats, NVLink / IB |
| Work orders & crews | CUDA kernels, warps, coalescing, shared memory, occupancy, streams, reduction |
| Tooling & die shop | GEMM, kernel fusion, FlashAttention, Triton, MoE kernels |
| Quality control | PyTorch Profiler, Nsight Systems / Compute, methodology, observability |
| Warehouse management | Memory breakdown, mixed precision, ZeRO, FSDP, recomputation, offload |
| Multi-plant cooperation | DP, TP, PP, SP / CP, EP, 3D / 5D parallelism |
| Logistics | Collectives, ring / tree, NCCL, overlap, cluster networks |
| Automated line | Eager overhead, torch.compile, CUDA Graphs, runtime design |
| Supply chain | Data loading, data formats, checkpoints |
| Safety | Training stability, high availability |
| Order fulfillment | Prefill / decode, continuous batching, KV cache, PagedAttention, speculative decoding, PD disaggregation, MoE inference |
| Frontier & practice | RLHF / DPO, hands-on project ladder, interview questions |

## Field notes

Real deployments, measured numbers.

- [Serving DeepSeek-V4.1-Flash on 8× A100 PCIe without NVLink: what limits it and what helped](https://wuxuedaifu.github.io/AI-Infra-Factory/notes/dsv41-a100-pcie.html) (2026-12-31) · [中文](https://wuxuedaifu.github.io/AI-Infra-Factory/notes/dsv41-a100-pcie.zh.html)

## Run locally

No build step and no dependencies. Clone the repo and open `index.html` in a browser.

```bash
git clone https://github.com/wuxuedaifu/AI-Infra-Factory.git
open AI-Infra-Factory/index.html      # or serve it: python3 -m http.server
```

The site opens in English; switch to 中文 with the toggle at the top. Your progress ("mark as learned") and language choice are saved in your browser's localStorage.

## Feedback

Found an error or want a new station? Please [open an issue](https://github.com/wuxuedaifu/AI-Infra-Factory/issues).

## License

Code: [MIT](LICENSE). Text, analogies, diagrams and animations: [CC BY-SA 4.0](LICENSE-CONTENT.md).
Numbers marked "illustrative" are derived for teaching. Measure real performance on your own hardware.
