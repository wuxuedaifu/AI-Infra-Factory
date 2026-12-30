# AI Infra 超级工厂

**把 GPU、CUDA、分布式训练和大模型推理，当成一座工厂来学。**

[**▶ 打开网站**](https://wuxuedaifu.github.io/AI-Infra-Factory/) · 68 个工位 · [English](README.md) / 中文（网站右上角可切换语言）

[![AI Infra 超级工厂思维导图](docs/mindmap-en.png)](https://wuxuedaifu.github.io/AI-Infra-Factory/)

<table>
<tr>
<td width="33%"><img src="docs/cuda-kernel-en.gif" alt="CUDA kernel 就是一张工单"><br><b>Kernel = 一张工单</b><br>老板（CPU）下发工单，班组（block）进车间（SM）干活。</td>
<td width="33%"><img src="docs/ring-allreduce-en.gif" alt="Ring All-Reduce 就是环形接力送货"><br><b>Ring All-Reduce = 环形接力送货</b><br>各分厂沿环传递货箱，直到每家都拿到总和。</td>
<td width="33%"><img src="docs/pipeline-en.gif" alt="流水线并行就是装配流水线"><br><b>Pipeline = 装配流水线</b><br>微批次填满产线，气泡就是空闲的工位。</td>
</tr>
</table>

## 为什么做这个

Warp、ZeRO、Ring All-Reduce、KV Cache 这些概念读的时候都懂，过几天就忘，因为它们很抽象，和生活里的任何东西都对不上。

这里把每个知识点都放进同一座**工厂**里：GPU 是工厂，SM 是车间，Warp 是 32 人齐步走的一排，HBM 是大仓库，NCCL 是物流公司。训练大模型就是造产品，推理就是接单交货。68 个工位用同一套比喻，彼此能串起来。

## 每一页有什么

| 板块 | 内容 |
|---|---|
| 工厂里的故事 | 一个具体场景：问题、技巧、代价 |
| 对照表 | 工厂里的东西 → 真实术语 → 为什么像 |
| 动画 | 逐步演示，可播放 / 暂停 / 单步，带字幕 |
| 真正的概念 | 工程深度的定义、公式和关键事实 |
| 例子 | 算好的数字或可运行的代码 |
| 误区 + 面试题 | 自测题与参考答案 |
| 一句话记住 | 带走的那句话 |
| 参考资料 | 公开论文与官方文档 |

部分页面还有计算器：模型显存、KV Cache 大小、流水线气泡、占用率、投机解码加速比、checkpoint 间隔等。

## 13 个部门

| 部门 | 内容 |
|---|---|
| 厂长办公室 | 指标、MFU、Roofline、瓶颈分析、全栈视角 |
| 厂房与设备科 | GPU 架构、存储层次、Tensor Core、数值格式、NVLink / IB |
| 工单与班组 | CUDA kernel、warp、合并访存、共享内存、占用率、stream、归约 |
| 工装与模具车间 | GEMM、算子融合、FlashAttention、Triton、MoE kernel |
| 质检科与秒表 | PyTorch Profiler、Nsight Systems / Compute、方法论、可观测性 |
| 仓库管理部 | 显存拆解、混合精度、ZeRO、FSDP、重计算、卸载 |
| 多工厂协作 | DP、TP、PP、SP / CP、EP、3D / 5D 并行 |
| 物流调度中心 | 集合通信、ring / tree、NCCL、计算通信重叠、集群网络 |
| 自动化产线 | Eager 开销、torch.compile、CUDA Graphs、运行时设计 |
| 原料供应链 | 数据加载、数据格式、checkpoint |
| 安全生产部 | 训练稳定性、高可用 |
| 接单交付中心 | Prefill / Decode、连续批处理、KV Cache、PagedAttention、投机解码、PD 分离、MoE 推理 |
| 新产品线与练兵场 | RLHF / DPO、实战项目阶梯、面试题 |

## 实测笔记

真实部署，实测数据。

- [在没有 NVLink 的 8 卡 A100 PCIe 上部署 DeepSeek-V4.1-Flash：瓶颈在哪，什么有用](https://wuxuedaifu.github.io/AI-Infra-Factory/notes/dsv41-a100-pcie.zh.html)（2026-12-31）· [English](https://wuxuedaifu.github.io/AI-Infra-Factory/notes/dsv41-a100-pcie.html)

## 本地打开

无需构建，没有依赖。克隆仓库后用浏览器打开 `index.html` 即可。

```bash
git clone https://github.com/wuxuedaifu/AI-Infra-Factory.git
open AI-Infra-Factory/index.html      # 或者：python3 -m http.server
```

网站默认英文，点顶部的「中文」切换。学习进度（"标记为已学"）和语言选择保存在浏览器的 localStorage 里。

## 反馈

发现错误或想补充新工位，欢迎[提 issue](https://github.com/wuxuedaifu/AI-Infra-Factory/issues)。

## 许可

代码：[MIT](LICENSE)。文字、比喻、图示与动画：[CC BY-SA 4.0](LICENSE-CONTENT.md)。
标注「示意」的数字是为教学推导的，真实性能请在自己的硬件上测量。
