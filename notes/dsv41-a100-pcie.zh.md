---
title: "在没有 NVLink 的 8 卡 A100 PCIe 上部署 DeepSeek-V4.1-Flash：瓶颈与优化深度解析"
date: 2026-12-31
---

*实测笔记，2026-12-31。vLLM 0.35.0，DeepSeek-V4.1-Flash-1214（权重 475 GB），8 × A100 80GB PCIe Gen3。除标明"估算"的地方外，所有数字都是实测；估算都附有推导过程。英文原文：[Serving DeepSeek-V4.1-Flash on 8× A100 PCIe without NVLink](https://wuxuedaifu.github.io/AI-Infra-Factory/notes/dsv41-a100-pcie.html)*

公开资料里讲大 MoE 模型部署的，大多默认用的是带 NVLink 的 H100/H200。可现实中大量算力是另一种形态：普通服务器（经常还是虚拟机）里的 A100 80GB **PCIe** 卡，**GPU 之间没有 P2P**。在这种机器上，常见的建议（"上 TP8"、"开 custom all-reduce"、"用 FP8"）要么做不到，要么没效果。

本文完整记录在这种硬件上部署 DeepSeek-V4.1-Flash 的技术细节：

- 拓扑结构，以及在这种拓扑上的通信代价模型（第 1 节）；
- 模型里决定部署方式的那些结构（第 2 节）；
- 从模型的 KV 共享结构推导出：为什么只有一种并行方式可行（第 3 节）；
- 三个 vLLM bug、实际的补丁代码，以及最难的那个修复为什么在数学上严格等价（第 4 节）；
- 逐项解释的部署配置（第 5 节）和测试方法（第 6 节）；
- 性能拆解：prefill、DSpark、MoE decode 三个代价模型（第 7–8 节）；
- 试过但没用的方法（第 9 节）；
- prefix cache 和 KV 容量的定量分析（第 10 节）；
- INT8 压缩 all-reduce：算法、Triton kernel、误差分析、测试结果和上游 PR（第 11 节）；
- 运维经验和清单（第 12–13 节）。

## 一句话总结

| | |
|---|---|
| 硬件 | 8 × A100 80GB PCIe Gen3，所有 GPU 之间 `PHB`，**无 P2P**；NCCL all-reduce 总线带宽 **3.15 GB/s** |
| 并行方式 | **TP4 × PP2，第 20 层切分**：8 张 A100 上唯一能跑 DSpark 的配置；原版 vLLM 0.35/0.36 需要三个修复 |
| decode | 单用户 111 tok/s（DSpark 每步 2.41–2.64 token）；16 用户总计 224 tok/s；512K 上下文时仍只要 11–12 ms/token |
| prefill | 8K 到 512K 都稳定在 **约 2.7K tok/s**；512K 冷启动首字 193 s，命中缓存 3.3 s |
| 质量 | GSM8K 99.0，图片问答 23/23，工具调用 133/140，32K–512K 大海捞针全部找到 |
| 有用的 | 用对 prefix cache（27K 输入：9.9 s → 0.32 s）；INT8 压缩 all-reduce（通信快 1.44–1.70 倍，冷启动 prefill 快 1.31–1.33 倍，精度不变），[vllm#79119](https://github.com/vllm-project/vllm/pull/79119) |
| 没用的 | 调 NCCL 环境变量、kernel 优化、TP8、PP4/PP8、FP8 KV cache、同机第二个副本 |

---

## 1. 拓扑结构与通信代价模型

```
$ nvidia-smi topo -m        # 所有 GPU 之间：PHB（经过 PCIe 主桥）
$ nvidia-smi topo -p2p r    # 所有 GPU 之间：CNS（芯片组不支持）→ 没有 P2P
```

没有 P2P 时，GPU 到 GPU 的一次拷贝其实是两次 DMA，中间经过主机内存：显存 → 锁页主机缓冲区 → 显存。在同配置的本地机器上实测：

| 测量项 | 数值 |
|---|---|
| 单卡单独做主机 ↔ 显存拷贝 | 约 7.3 GB/s |
| 所有卡同时拷贝（共享上行链路） | 合计约 11.5 GB/s |
| NCCL `all_reduce` 总线带宽，4 卡 | **约 3.15 GB/s** |

**代价模型。** N 个 rank 做 S 字节的 ring all-reduce，每个 rank 收发 2(N−1)/N · S 字节。NCCL 报告的是 *总线带宽* = 算法带宽 × 2(N−1)/N，所以 N = 4 时：

```
algbw = busbw / (2·3/4) = 3.15 / 1.5 ≈ 2.1 GB/s
T(S)  ≈ S / algbw
```

一次 80 MB 的 all-reduce 因此约需 38 ms。第 7 节的所有数字都建立在这个模型上。

拓扑带来的其他后果：

- **vLLM custom all-reduce 不可用。** 它在 SM80 上的 two-shot kernel 直接读取其他卡的显存，需要完整 P2P。vLLM 会退回 NCCL；`--disable-custom-all-reduce` 只是把这一点写明。FlashInfer 的 all-reduce 在 4 卡时也不支持。
- **流水线并行的 stage 间传输也走 NCCL**（日志里有 "PP GPUs are not all directly connected"）。
- **GPU 顺序和 NUMA 无所谓。** 虚拟机把每张卡都报告为 CPU 亲和 0–63、NUMA −1，所有路径都一样。副作用：vLLM 会自动用 `numactl --cpunodebind=0 --preferred=0` 绑定 worker，在这种虚拟机上所有 worker 都落在 node 0。

## 2. 从部署角度看这个模型

| 组件 | 细节 | 对部署的影响 |
|---|---|---|
| 文本模型 | 40 层，hidden 5120，64 个 query head / 1 个 KV head（MLA 风格，head_dim 512） | 每层一次张量并行 all-reduce，每 token 10 KB（5120 × BF16） |
| MoE | 384 个路由专家（top-6）+ 1 个共享专家；专家权重 FP4 | A100 没有原生 FP4/FP8：专家在 Marlin 上做 weight-only 计算。TP4 时每个 rank 分到 2304 宽专家中的 576 列，无需 padding |
| 稠密层 | FP8，32×32 分块，ue8m0 缩放 | 加载时反量化成 BF16 用 cuBLAS；decode 时 24 行以内用 FP8 GEMV |
| 注意力 | 压缩稀疏注意力。压缩比：第 0–1 层为 0，第 2–19 层为 2，第 20–39 层为 1。KV 源层：2、8、14、20；索引源层：2、8、14、20、24、28、32、36 | prefill 代价随长度线性增长；KV 共享限制了流水线切分点（第 3 节） |
| decoder replay | 第 21–39 层复用第 20 层的 KV；prefill 时只对最后 128 个 token 做有界的 "replay" | bug 3 的根源（第 4 节） |
| mHC | 4 路隐状态流，由 `pre_mix` / `post_mix` / `res_mix` 矩阵混合 | SM80 上用 CuTe DSL kernel |
| Engram | 第 1、14 层的 n-gram 查表，每张约 3.84 亿行 × 256 FP8（约 94 GB） | 按 TP 切分放在主机锁页内存：每 rank 每表 23.6 GiB，PP stage 0 上合计约 190 GB |
| DSpark drafter | 同一 checkpoint 里的 `mtp.0-2.*`：3 层，128 个专家 top-3；读目标模型第 37–39 层；没有自己的 embedding 和 LM head | 必须在最后一个 PP stage；复用目标模型的 embedding（bug 2） |
| 视觉 | 32 层视觉塔 | 带图片的请求首字多约 0.5 s |

SM80 上没有 DeepGEMM 和 FlashMLA（都要 SM90+）。vLLM 0.35 用自己的 `AMPERE_SPARSE_MLA_DSV41` kernel，KV 用 DeepSeek 的 4-bit `nvfp4_ds_mla` 格式存储。对这个模型传 `--attention-backend` 会直接报错。

## 3. 为什么只有一种并行方式可行

**先看内存。** TP4 铺满 8 卡时，权重在 PP stage 0 上每卡 37.75 GiB，stage 1 上每卡 40.14 GiB。一个副本就占满整台机器，第二个副本放不下。

**KV 共享约束。** 有些层复用前面源层（2、8、14、20 和各索引源层）的 KV cache 和索引 cache。如果流水线切分把某层和它的源层分到不同 stage，vLLM 就需要 *跨 stage cache relay*。在 vLLM 0.35 里（`models/deepseek_v41/nvidia/model.py` 约第 869 行），relay：

1. 不允许投机解码，用了它就不能用 DSpark；
2. 需要打包格式的 FlashMLA 或 MegaAttn cache 类，这些只有 SM90+ 才有。所以在 A100 上，**即使不开投机解码**也会拒绝启动：

```
NotImplementedError: ... cross-stage cache relay requires packed FlashMLA caches ... without ... speculative decoding
```

所以在 A100 上只能在 *不需要 relay* 的位置切分：后面的层不依赖前一个 stage 的 cache。这样的位置只有第 1、2、8、14、20 层之后。

| 并行方式 | 结果 |
|---|---|
| PP4 / PP8（任何切法） | 某个切分点需要 relay → 起不来 |
| TP2 × PP4，只在无 relay 点切（0–7 / 8–13 / 14–19 / 20–39） | 最后一个 stage 有 20 层 + drafter，TP2 下每卡约 80 GiB → 放不下 |
| TP8 + DSpark | 原版 vLLM 能跑；8 rank all-reduce 走同样的链路：algbw ≈ busbw / (2·7/8)，按实测约 3 GB/s 总线带宽算约 1.7 GB/s（TP4 是 2.1），prefill 约慢 20%（估算，没测） |
| **TP4 × PP2，第 20 层切分** | 无需 relay；drafter 读的第 37–39 层都在最后一个 stage → **修完三个 bug 后可用** |

## 4. 三个 bug 和补丁

三个问题在原版 0.35.0 上都能复现；0.36.0 源码包里代码相同。

### Bug 1：DSpark 拒绝流水线并行

```
DeepseekV41ForCausalLM does not support dspark with pipeline parallelism
```

DSpark（和 EAGLE-3 一样）用目标模型第 37–39 层捕获的 *辅助隐状态* 作为 drafter 的输入。在流水线并行下，vLLM 只有在模型声明 `supports_aux_hidden_states_over_pp` 时才允许这么做，而 V4.1 模型没声明。但不能无脑声明：如果某个辅助层在前面的 stage，没有任何机制把它传过去。所以补丁声明支持，同时拒绝不支持的切法：

```python
class DeepseekV4Model(nn.Module, EagleModelMixin):
    supports_aux_hidden_states_over_pp = True

    def _set_aux_hidden_state_layers(self, layers):
        super()._set_aux_hidden_state_layers(layers)
        pp = get_pp_group()
        if pp.world_size < 2:
            return
        # 第 idx 层捕获的是该层的*输入*流（即第 idx-1 层的输出），
        # 所以在最后一个 stage 上它必须严格位于该 stage 第一层之后。
        if pp.is_last_rank:
            bad = [i for i in self.aux_hidden_state_layers if i <= self.start_layer]
        else:
            bad = [i for i in self.aux_hidden_state_layers if i <= self.end_layer]
        if bad:
            raise NotImplementedError(f"aux layers {bad} are not on the last PP stage ...")
```

### Bug 2：最后一个 stage 上 drafter 没有 embedding

```
DSparkDeepseekV4ForCausalLM needs the target input embedding, but it is unavailable on this PP stage
```

drafter 共享目标模型的 `embed.weight`。流水线并行下 embedding 只在 stage 0（其他 stage 上是 `PPMissingLayer`），而 drafter 跑在最后一个 stage。drafter 是在 `single_pp_stage()` 里构建的，所以 `get_pp_group()` 只报告 1 个 rank；要用 `in_single_pp_stage()` 才能知道真实的 PP 大小 > 1。这种情况下让 drafter 从 checkpoint 自己加载一份：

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

代价：最后一个 stage 上多一份按 TP 切分的 embedding。

### Bug 3：不开投机解码，PP2 也会崩

```
AssertionError  (在 DeepseekV4Model._run_layers 中)
```

前向计算先正常跑 `range(start_layer, decoder_replay_start)`，再跑 replay 层。切分点在第 20 层时，stage 1 上 `start_layer == decoder_replay_start == 20`，第一个范围为空，`_run_layers` 断言失败。简单跳过这次调用也不行：replay 层期望拿到的是 *上一层尚未完成的输出*（`hidden_states`、`post_mix`、`res_mix`、`residual`），而不是 stage 的输入。

mHC 在每层结束时这样更新 4 路残差流：

```
residual' = post_mix · x + res_mix · residual
```

所以取 **x = 0、post_mix = 0、res_mix = I**，就得到 `residual' = residual`，正好是传进来的隐状态流。replay 层看到的输入和一个 stage 的第一层完全一样：

```python
if self.start_layer == self.decoder_replay_start:
    residual = hidden_states                       # 传入的 [rows, hc_mult, hidden] 隐状态流
    hidden_states = residual.new_zeros((rows, hidden))
    post_mix = torch.zeros((rows, hc_mult, 1), dtype=torch.float32, device=dev)
    res_mix = torch.eye(hc_mult, dtype=torch.float32, device=dev).expand(rows, hc_mult, hc_mult).contiguous()
else:
    hidden_states, residual, post_mix, res_mix, pre_mix = self._run_layers(...)
```

乘以精确的 0 和精确的单位矩阵在浮点下也是精确的，但 mHC kernel 是融合实现，所以我们没有只依赖代数推导，而是测了真实 kernel：kernel 级测试在不同 token 数下比较这条路径和正常路径，在 SM80 上**逐位一致**。

### 没有 8 张卡和 475 GB 权重怎么测

把 config 缩小（16 个专家，减小 `engram_num_embeddings`；Engram 要求 24 个哈希头的素数之和 ≤ 表大小），用 `--load-format dummy` 在本地 2 张 A100 上跑 TP1 × PP2，三个失败都能复现。一个坑：这个模型用随机权重时，greedy 输出**每次运行都不一样**（两次原版运行 18 条里有 17 条不同），所以比对输出 token 什么也证明不了。数值正确性要用 kernel 级测试验证。

上游也有相关 PR（[#63619](https://github.com/vllm-project/vllm/pull/63619)、[#72986](https://github.com/vllm-project/vllm/pull/72986)），我们在两个 PR 下都贴了 A100 验证结果。

## 5. 部署配置逐项解释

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

| 参数 | 原因 |
|---|---|
| `expandable_segments:True` | chunked prefill + 投机解码会产生大量不同大小的激活，这个选项减少显存碎片 |
| `num_speculative_tokens_per_batch_size` | 1–8 个运行中请求时猜 K = 4 个，9–32 个时 3 个，33–128 个时 2 个（原因见第 8 节） |
| `enable_adaptive_verification: false` | PP > 1 时不支持 |
| `--engram-config cpu_offload` | Engram 表放在主机锁页内存并按 TP 切分；`peer_group_*` 选项需要 TP1 PP1 |
| `--max-num-batched-tokens 8192` | prefill 分块大小。prefill 时间和 token 数成正比，块更大不会更快；块更小能缩短 decode 卡顿（第 8 节） |
| `cudagraph_mode FULL_DECODE_ONLY` | decode 步用完整 CUDA Graph（128 个大小，捕获约 30 s，占 1.5–2 GiB）。对这个模型，vLLM 无论如何都会自动开启 breakable CUDA Graph 并强制 compile mode 为 NONE |
| `--disable-custom-all-reduce` | 明确退回 NCCL（没有 P2P） |
| *不加* `--enable-prefix-caching` | vLLM 0.35 默认开启 |
| *不加* `--kv-cache-dtype` | KV 已经是 4-bit `nvfp4_ds_mla`；FP8 反而**更大** |
| `--gpu-memory-utilization 0.94` | vLLM 0.35 的可扩展 KV cache 在预热后自行确定大小；小于 1.0 只会让 KV 变小 |

网上教程里的无效设置：`VLLM_USE_V2_MODEL_RUNNER=1` 在 0.35 里只打一条警告（V1 已删除）；`--additional-config` 里的 `enable_fused_mc2`、`enable_flashcomm1`、`enable_shared_expert_dp` 在 vLLM 0.35 里不存在（看起来是 vllm-ascend 的参数）。

## 6. 测试方法

- **客户端：** 闭环测试（每个用户上一个请求结束后才发下一个），经过生产网关；排除预热；greedy 解码；最多 16 个并发用户，避免给生产增加太多负载。首字时间里含约 0.13 s 网关和网络开销。
- **负载：** 聊天 = 1,024 输入 / 256 输出 token；图片 = 256 个文本 token + 一张不重复的 1024×1024 图片；长输入 = 一次一个请求，"针"放在 35% 深度，关闭思考模式。
- **指标：** 首字时间（TTFT）、每 token 生成时间（TPOT）、流式输出间隔（ITL）、每用户生成速度，以及从 vLLM Prometheus 计数器算出的 DSpark 接受率（`spec_decode_num_accepted_tokens_total / spec_decode_num_draft_tokens_total`），每轮前后各采一次。
- **质量：** GSM8K（300 题）、图片问答（23 题：计数、OCR、颜色、位置、图表、双图比较）、140 个用例的工具调用测试、4K 到 512K 的大海捞针。
- **噪声：** 每个点单次运行；小于约 5% 的差异属于噪声。

## 7. 基线结果

| 负载 | 用户数 | 输出 tok/s | 每用户 tok/s | 首字 p50 / p95 | TPOT p50 / p99 | ITL p99 | 每步 token |
|---|---|---|---|---|---|---|---|
| 聊天 | 1 | 89 | 110.9 | 0.51 / 0.56 s | 9.0 / 13.5 ms | 25 ms | 2.46 |
| 聊天 | 4 | 124 | 34.8 | 0.57 / 0.65 s | 28.8 / 38.7 ms | 539 ms | 2.49 |
| 聊天 | 16 | 224 | 15.3 | 0.69 / 1.17 s | 65.3 / 99.0 ms | 632 ms | 2.41 |
| 8K 输入 | 1 | 47 | 112.7 | 3.11 / 3.67 s | 8.9 / 14.1 ms | 25 ms | 2.42 |
| 图片 | 1 | 77 | 113.6 | 1.00 / 1.02 s | 8.8 / 12.7 ms | 27 ms | 2.47 |
| 图片 | 4 | 107 | 30.8 | 1.07 / 1.89 s | 32.5 / 40.6 ms | 971 ms | 2.64 |
| 图片 | 16 | 172 | 11.8 | 1.16 / 2.06 s | 84.5 / 130.1 ms | 1,015 ms | 2.50 |

每用户速度只算生成阶段；总吞吐还包含首字等待，所以 1 个用户时每用户 111、总计 89。

| 输入长度 | 冷启动首字 | prefill tok/s | 大海捞针 | 命中缓存的重复请求首字 | 该上下文下 TPOT |
|---|---|---|---|---|---|
| 32K | 11.7 s | 2,735 | 找到 | 0.37 s | 11.3 ms |
| 128K | 46.5 s | 2,752 | 找到 | 0.86 s | 12.2 ms |
| 256K | 93.6 s | 2,736 | 找到 | 1.63 s | 11.5 ms |
| 512K | 192.6 s | 2,658 | 找到 | 3.31 s | 10.7 ms |

输入长度变化 16 倍，prefill 吞吐基本不变；512K 时的 decode 和 32K 时一样快：压缩稀疏注意力让注意力开销不会平方增长。**长输入延迟完全是 prefill 吞吐的问题。**

## 8. 时间花在哪：三个代价模型

### 8.1 prefill：计算 + 每层一次 all-reduce

一个 8,192 token 的 chunk：

```
每次 all-reduce 数据量  = 8192 token × 5120 × 2 B   = 80 MB
每次 all-reduce 时间    ≈ 80 MB / 2.1 GB/s         ≈ 38 ms
每个 chunk 的 all-reduce ≈ 40 次（每层一次）       ≈ 1.5 s
实测 chunk 时间         = 8192 / 2,750 tok/s       = 2.98 s
```

按这个模型，all-reduce 约占 prefill 的**一半**，另一半是 GEMM、Marlin MoE 和注意力。（最初我们按每层两次 all-reduce 算，每个 chunk 80 次 ≈ 3.05 s，得出"prefill 几乎全是通信"的结论，后来仔细数过才修正。生产 pod 没有做过 profile，所以这个比例是估算。）

阿姆达尔定律因此给所有通信优化设了上限：如果占比 *f* ≈ 0.5 的部分加速 *s* 倍，总加速比为 1 / ((1−f) + f/s)。*s* = 1.6–1.7 时为 **1.23–1.26 倍**；即使链路无限快，也只有 2 倍。

### 8.2 DSpark：为什么每步 2.46 个 token，为什么负载高时要减少 K

实测各位置接受率（在前面都接受的条件下，第 *i* 个猜测被接受的概率）：**0.72 / 0.38 / 0.25 / 0.12**。每次验证步的期望 token 数 = 1 个奖励 token + 被接受的猜测：

```
E[每步 token] = 1 + 0.72 + 0.38 + 0.25 + 0.12 = 2.47      （实测：2.46）
```

每多猜一个 token，验证时就多算一个完整 token（MoE、注意力、all-reduce 数据量），但第 4 个猜测只贡献 0.12 个 token。GPU 空闲时（1–8 个用户）这部分额外计算几乎免费，K = 4 划算。负载高时，每个验证 token 都在和其他用户的 token 抢资源，所以 9–32 个用户用 K = 3，33–128 个用 K = 2。日志确认在 PP2 下这个策略生效：1 和 4 个用户时平均 K 为 4.00，16 个用户时为 3.39–3.54。

单用户每步约 22 ms（TPOT 9.0 ms × 2.46 token）。

### 8.3 并发时的 decode：MoE 专家覆盖率

4 个用户时每步增长到约 72 ms；从 1 到 16 个用户，吞吐只从 89 涨到 224 tok/s。两个原因：

**1. prefill 卡顿（4 用户时约 19%）。** 一个 1,024 token 的 prefill 约 0.37 s，期间所有正在生成的用户都要等（4 用户时 ITL p99 0.54 s，带图片时约 1 s）。

**2. 读取 MoE 权重。** decode 受显存带宽限制，开销基本等于要读的专家权重量。一步里有 T 个 token、384 个专家做 top-6 路由，假设路由大致均匀，被用到的不同专家数期望为

```
E[专家数] = 384 · (1 − (1 − 6/384)^T)
```

| 场景 | token 数 T | 不同专家数 | 相对 1 用户 |
|---|---|---|---|
| 1 用户，K = 4 | 5 | 约 29 | 1× |
| 4 用户，K = 4 | 20 | 约 104 | 约 3.6× |
| 16 用户，K ≈ 3.4 | 约 70 | 约 256 | 约 8.8× |

4 个用户时每层要读的专家权重约是 1 个用户时的 3.6 倍；到 16 个用户，每步都要用到三分之二的专家。真实路由并不均匀，所以这只是近似，但它解释了曲线的形状：对 384 专家的 MoE，batching 带来的收益远小于稠密模型，直到所有专家都已经在读为止。

**缓解卡顿：** 更小的 prefill 分块（`--max-num-batched-tokens 4096`）能把每次卡顿减半（长输入每块约 1.5 s 而不是约 3 s），prefill 总时间不变。还没做 A/B 测试。

## 9. 试过但没用的

| 尝试 | 结果与原因 |
|---|---|
| 扫一遍常用 NCCL 环境变量 | 没有比默认值更快的：瓶颈在 PCIe/主机路径，不在 NCCL 的策略 |
| kernel profile：cuBLAS GEMM、Marlin MoE、稀疏 MLA 注意力、mHC、Engram 查表 | 没有明显慢的 kernel；A100 上没有值得做的 kernel 优化 |
| custom all-reduce / FlashInfer all-reduce | 需要 P2P / 4 卡不支持 |
| PP4、PP8、TP2 × PP4 | 起不来 / 放不下（第 3 节） |
| 同机第二个副本 | 权重已占满 8 卡，每卡 38–40 GiB |
| FP8 KV cache | KV 已经是 4-bit |
| 跨层共享 KV 的新研究（如 LastKV） | 减少的是 KV 大小，不是 prefill 计算；需要重新训练；对稠密注意力模型仍是 O(n²)；解决不了首字时间 |

## 10. prefix cache 与 KV 容量

### 10.1 缓存怎么判断命中

vLLM 的 prefix cache 把 prompt 按固定大小分块做哈希，每块的哈希包含前一块的哈希。只有当**它之前的每一个 token** 都相同，这一块才能复用。前面改一个 token，后面全部作废。

用约 27K token 的文档实测，每种写法请求两次：

| 写法 | 第 1 次 | 第 2 次 |
|---|---|---|
| 文档在前，问题在后 | 9.97 s | **0.33 s** |
| 多轮对话原样带上历史 | 9.83 s | **0.32 s**、0.32 s |
| 问题在前，文档在后 | 9.86 s | 9.95 s（未命中） |
| system prompt 里带时间戳 | 9.95 s | 9.84 s（未命中） |

### 10.2 agent 循环里的长 prompt 是逐步增长的

agent 工具每一轮在 prompt 后面追加内容，所以每轮只需要对新增部分做 prefill：

```
每轮首字 ≈ T_hit(上下文) + 新增 token / prefill 速度
```

其中 prefill 速度不随上下文下降（第 7 节），512K 时 `T_hit` 为 3.3 s（实测全部命中的重复请求）。估算 512K 上下文下每轮首字：**新增 1K ≈ 3.5–4 s，新增 5K ≈ 5 s，新增 20K ≈ 10 s**，而不是 193 s。只有未命中时才会回到冷启动：工具改写了前面的内容（上下文压缩、截断旧的工具输出）、会话被挤出缓存，或多副本时请求落到了别的副本。缓存不会减少一个会话的总 GPU 计算量，只是把它分摊到各轮。

### 10.3 容量

启动日志显示：KV 内存在 PP stage 0 每卡 31.0 GiB，stage 1 每卡 16.4 GiB（合计约 190 GiB），vLLM 报告 **2390 万 token**，即 22.8 个 1M token 的并发请求：

```
190 GiB / 2390 万 token ≈ 每 token 8.5 KB（8 卡合计）
一个 512K 会话          ≈ 4.2 GiB  →  约 45 个完全缓存的 512K 会话
```

先用完的是 prefill 吞吐：一个每分钟新增约 5K token 的 agent 需要约 83 tok/s 的 prefill，所以约 2,700 / 83 ≈ **30 个活跃用户**就会占满（估算）。主机内存也不是免费的 KV 层：503 GB 里 Engram 已经锁了约 190 GB。

`--max-model-len` 限制单请求的输入 + 输出，不按请求预留内存（KV 分页），调小它不会增加并发。对逐步增长的会话保留 1M 没问题；真正的风险是一次性粘贴 1M，会占住 prefill 5–7 分钟，这属于网关策略问题。

## 11. INT8 压缩 all-reduce

### 11.1 算法

在 vLLM 的 PyNccl 封装之上实现的两阶段 all-reduce，思路和 ROCm 的 QuickReduce 一样：

```
每个 rank 上的输入 x（BF16，n 个数），共 N 个 rank
1. quant_pack:   把 x 切成 N 段；每 32 个数一组：s = max|x|/127，q = round(x/s) ∈ [-127,127]
                 每段打包为 [C 个 int8][C/32 个 FP32 缩放因子]
2. all_to_all:   rank i 从每个 rank 收到第 i 段            （相当于 reduce-scatter）
3. sum_requant:  反量化 N 份第 i 段，FP32 求和，重新量化（新的缩放因子）
4. all_gather:   每个 rank 收到所有已归约的段
5. dequant:      解包并反量化回 BF16
```

### 11.2 传输量

```
BF16:  每个数 2 字节
INT8:  1 字节 + 每 32 个数 4 字节 = 每个数 1.125 字节   → BF16 的 0.5625 倍
```

第 2、4 步各传每个 rank 打包张量的 (N−1)/N，和 ring all-reduce 的 reduce-scatter、all-gather 两个阶段传输量相同，所以在带宽受限的链路上 0.56 倍直接体现为时间。

### 11.3 kernel

三个融合的 Triton kernel，每个只扫一遍显存。核心是求和再量化这一步：

```python
@triton.jit
def _sum_requant_kernel(q_in, s_in, q_out, s_out, world_size, blocks_per_chunk,
                        chunk_bytes, BLOCK: tl.constexpr, NB: tl.constexpr):
    local_b = tl.program_id(0) * NB + tl.arange(0, NB)       # NB 组，每组 32 个数
    mask = local_b < blocks_per_chunk
    cols = tl.arange(0, BLOCK)[None, :]
    acc = tl.zeros((NB, BLOCK), dtype=tl.float32)
    for w in range(world_size):                               # 每个 rank 一段
        q = tl.load(q_in + w * chunk_bytes + local_b[:, None] * BLOCK + cols,
                    mask=mask[:, None], other=0).to(tl.float32)
        scale_off = (w * chunk_bytes + blocks_per_chunk * BLOCK) // 4 + local_b
        acc += q * tl.load(s_in + scale_off, mask=mask, other=0.0)[:, None]
    scale = tl.maximum(tl.max(tl.abs(acc), axis=1), 1e-30) / 127.0
    q = _round_clamp_int8(acc / scale[:, None])
    tl.store(q_out + local_b[:, None] * BLOCK + cols, q, mask=mask[:, None])
    tl.store(s_out + (blocks_per_chunk * BLOCK) // 4 + local_b, scale, mask=mask)
```

主机侧只有几行：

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

接入点在 `CudaCommunicator.all_reduce` 的 PyNccl 分支：

```python
if pynccl_comm.world_size > 1 and should_use_nccl_quant_all_reduce(input_):
    return nccl_quant_all_reduce(input_, pynccl_comm)

def should_use_nccl_quant_all_reduce(inp):
    return (envs.VLLM_NCCL_QUANT_ALLREDUCE == "INT8"
            and inp.dtype in (torch.bfloat16, torch.float16)
            and inp.numel() * inp.element_size() >= envs.VLLM_NCCL_QUANT_ALLREDUCE_MIN_SIZE_KB * 1024
            and not torch.cuda.is_current_stream_capturing())
```

### 11.4 设计取舍

- **用 INT8 而不是 FP8：** A100 没有 FP8 硬件；每 32 个数一个缩放因子的 INT8 精度足够（11.5 节）。
- **FP32 累加：** N 段反量化后求和，除 FP32 舍入外是精确的；量化误差只引入两次（发送前、求和后），而不是 N 次。
- **融合很关键：** 第一版用 PyTorch 算子拼起来，多扫了好几遍显存，只比 NCCL 快 1.1–1.2 倍。融合 kernel 达到 1.6–1.7 倍。
- **大小阈值（默认 4 MiB），且 CUDA Graph 捕获时不用：** decode 的 all-reduce 只有几 KB，kernel 启动开销占主导，压缩反而更慢（11.6 节）。
- **所有 rank 必须走同一个分支。** 判断只依赖 dtype、大小和是否在捕获，所有 rank 都相同。任何依赖 rank 的判断（比如按计时选择）都可能让不同 rank 调用不同的集合通信，导致 NCCL 死锁。

### 11.5 误差分析

四舍五入到 255 个等级之一，每个数的误差在 [−s/2, s/2] 上均匀分布，均方根为 s/√12，其中 s = 该组 max|x|/127。对近似高斯分布的数，32 个样本的最大值约为 2.4σ，所以

```
均方根误差 ≈ (2.4σ / 127) / √12 ≈ 每次量化 σ 的 0.55%
两次量化（发送、重新量化）  →  ≈ 0.55% · √2 ≈ 0.8%
```

实测：相对 FP32 all-reduce 的相对均方根误差 **1.03–1.04%**（真实激活比高斯分布尾部更重，组内最大值更大）。作为对比，普通 BF16 NCCL all-reduce 因为部分和要舍入到 BF16，本身就有 0.18%（TP2）/ 0.23%（TP3）。这个误差每层进入残差流一次，所以下面的端到端精度测试比单次调用的误差更有说服力。

### 11.6 结果

**单项测速**（hidden 5120，BF16，每次调用耗时）：

| token 数 | MiB | TP2 NCCL | TP2 INT8 | 加速 | TP3 NCCL | TP3 INT8 | 加速 |
|---|---|---|---|---|---|---|---|
| 512 | 5 | 1.36 ms | 0.94 ms | 1.44× | 2.33 ms | 1.50 ms | 1.55× |
| 1024 | 10 | 2.74 ms | 1.86 ms | 1.48× | 4.52 ms | 2.86 ms | 1.58× |
| 2048 | 20 | 5.45 ms | 3.39 ms | 1.61× | 9.04 ms | 5.65 ms | 1.60× |
| 4096 | 40 | 10.67 ms | 6.79 ms | 1.57× | 18.24 ms | 10.70 ms | 1.70× |
| 8192 | 80 | 21.17 ms | 13.41 ms | 1.58× | 35.66 ms | 21.09 ms | 1.69× |

加速比低于传输量之比 1/0.5625 = 1.78，原因是三个 kernel 和额外的同步；rank 越多加速越明显。

**端到端**（一个 30B 稠密 BF16 模型，52 层，hidden 5120，TP2，eager，greedy）：

| | BF16 | 所有 all-reduce 都走 INT8 | INT8，默认阈值 |
|---|---|---|---|
| GSM8K（300 题） | 97.7% | 97.7% | – |
| MMLU-Pro（300 题） | 84.0% | 83.3%（在 95% 置信区间内，±4 分） | – |
| 32K / 131K 大海捞针 | 通过 | 通过 | 通过 |
| 32K 冷启动首字 | 17.2 s | 13.0 s | 13.0 s（**快 1.33 倍**） |
| 131K 冷启动首字 | 71.8 s | 54.7 s | 54.6 s（**快 1.31 倍**） |
| 每 token 生成时间 | 93 ms | **122 ms（+31%）** | 90 ms |

中间一列故意设得很严格（所有 all-reduce 包括 decode 都压缩），用来压测精度，同时也暴露了压缩小消息的代价：decode 慢了 31%。用默认阈值后，decode 不受影响，prefill 保留全部收益。

**对 DeepSeek-V4.1 的预期（按 8.1 节估算）：** f ≈ 0.5，TP4 下 s ≈ 1.6–1.7 → 冷启动 prefill 快 1.2–1.3 倍：32K 11.7 → 约 9–9.5 s，128K 46.5 → 约 36–38 s，512K 192.6 → 约 150–160 s；decode 和 DSpark 不变。真实权重下的 TP4 还没实测。

上游：[vllm-project/vllm#79119](https://github.com/vllm-project/vllm/pull/79119)，通过 `VLLM_NCCL_QUANT_ALLREDUCE=INT8` 和 `VLLM_NCCL_QUANT_ALLREDUCE_MIN_SIZE_KB` 开启。它和面向 NVLink + 对称内存的 [#39783](https://github.com/vllm-project/vllm/pull/39783) 互补。复现单项测速：

```
torchrun --nproc_per_node=2 benchmarks/kernels/benchmark_nccl_quant_allreduce.py
```

## 12. 运维经验

- **加载权重：** 生产 pod 每次启动 56–63 分钟（之前一个 pod 约 32 分钟，每分片约 47 秒）。可以把 475 GB 预先放到本地 NVMe，或先预热 page cache。
- **主机内存：** Engram 在 stage 0 上锁了约 190 GB；可用内存不足时锁页分配会失败。lazy 加载权重产生的 page cache 也算进容器内存限制：vLLM 分配 KV cache 时 cgroup 已经 100%。pod 至少给 300 GB，启动前清缓存。
- **重启代价很高**（加载要一个小时），配置改动先在灰度实例上测。
- **安全：** 在服务前面加认证（网关或 `--api-key`）；`/metrics` 和 API 在同一个端口上。

## 13. 给 PCIe A100 团队的清单

1. 先跑 `nvidia-smi topo -p2p r`。不是 `OK` → NCCL 走主机内存，只有几 GB/s；TP 尽量小。
2. 8 卡跑带 DSpark 的 DeepSeek-V4.1：只能 TP4 × PP2、第 20 层切分；原版 0.35/0.36 需要三个修复。
3. 别花几天时间调 NCCL 环境变量或写 kernel。
4. prompt 对缓存友好：前缀稳定、文档在问题前、不要在 prompt 前部放时间戳或请求 ID、多副本时做会话粘性路由。
5. 这个模型不要开 FP8 KV cache，它已经是 4-bit。
6. DSpark 的猜测长度随 batch 大小递减。
7. 想降低长输入延迟，用带大小阈值的压缩 all-reduce；在自己的模型上验证精度。
8. 给 Engram 预留主机内存，pod 内存留余量。

## 相关上游工作

- [#79119](https://github.com/vllm-project/vllm/pull/79119)：面向无 P2P GPU 的 INT8 压缩 NCCL all-reduce（可选开启）
- [#77897](https://github.com/vllm-project/vllm/pull/77897)：FP8 MoE 权重为 Marlin 原地重排（修复 A100 上加载时的 OOM）
- [#74542](https://github.com/vllm-project/vllm/pull/74542)：SM8x 上 Gemma4 默认用 FlashInfer（长输入首字时间最多快 1.9 倍）
- [#63619](https://github.com/vllm-project/vllm/pull/63619)、[#72986](https://github.com/vllm-project/vllm/pull/72986)：DSpark 配合流水线并行（已贴 A100 验证）
- [Dao-AILab/flash-attention#3397](https://github.com/Dao-AILab/flash-attention/pull/3397)：CuTe SM80 前向支持 head_dim 512、decode tile 和 SplitKV

*说明：每个点单次运行（±5% 属于噪声）；greedy 解码（真实采样时 DSpark 接受率会低一些）；INT8 精度只在一个模型上验证；prefill 时间占比、TP4 INT8 收益、agent 每轮延迟和用户容量在实测前都是估算。*
