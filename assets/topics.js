/* AI Infra 超级工厂 — 知识地图数据
   每个部门 = 一个工厂部门；每个 topic = 一页讲解 (topics/<id>.html)
   f: 工厂比喻（一句话）  s: 技术要点（一句话） */
window.FA_DEPTS = [
  { id: "method", name: "性能工程方法论", name_en: "Performance engineering", factory_en: "Plant manager's office", hook_en: "First learn to read the dashboard: is the factory fast, and where is it slow?", factory: "厂长办公室", color: "#e5482d",
    hook: "先学会看仪表盘：工厂到底快不快、慢在哪。",
    topics: [
      { id: "llm-training-basics", t: "大模型训练在干什么", t_en: "What LLM training actually does", f_en: "Every product goes through three steps: try, find faults, fix", s_en: "Forward / backward / optimizer step, scaling laws, three bottlenecks", f: "一件产品要过三道工序：试做、找茬、返修", s: "前向 / 反向 / 优化器更新，Scaling Law 与三大瓶颈" },
      { id: "perf-loop", t: "性能工程闭环", t_en: "The performance engineering loop", f_en: "Lean improvement: measure, locate, improve, re-check", s_en: "Measure \u2192 locate \u2192 optimize \u2192 regress-test; provable gains", f: "精益改善：先测量，再定位，再改进，再复检", s: "测量 → 定位 → 优化 → 回归验证，可证明的优化" },
      { id: "metrics", t: "延迟、吞吐与尾延迟", t_en: "Latency, throughput and tail latency", f_en: "Lead time per item vs daily output; the slowest 1% of orders", s_en: "P50/P99, QPS, TTFT, TPOT, tokens/s, Goodput", f: "单件交货时间 vs 日产量；最慢的那 1% 订单", s: "P50/P99、QPS、TTFT、TPOT、tokens/s、Goodput" },
      { id: "mfu", t: "MFU 算力利用率", t_en: "MFU: model FLOPs utilization", f_en: "OEE: how much of the time machines do useful work", s_en: "MFU = useful FLOPs / peak FLOPs; vs HFU", f: "设备综合效率 OEE：机器真正在干活的比例", s: "MFU = 实际有效 FLOPs / 峰值 FLOPs，HFU 的区别" },
      { id: "roofline", t: "Roofline 模型", t_en: "The roofline model", f_en: "A fast machine is useless if the conveyor can't feed it", s_en: "Arithmetic intensity FLOPs/byte; compute- vs memory-bound", f: "机器再快，传送带送料跟不上也白搭", s: "算术强度 FLOPs/Byte，计算受限 vs 访存受限" },
      { id: "bottleneck", t: "瓶颈分解与 Amdahl 定律", t_en: "Bottlenecks & Amdahl's law", f_en: "The slowest station sets the line's output", s_en: "Split slowness into compute / memory / comm / scheduling / I/O", f: "最慢的工序决定整条线的产量", s: "把慢拆成计算 / 访存 / 通信 / 调度 / I/O" },
      { id: "fullstack", t: "AI 系统全栈架构", t_en: "The full AI system stack", f_en: "Org chart from group HQ down to the bolts", s_en: "App \u2192 framework \u2192 compiler/runtime \u2192 libraries \u2192 driver \u2192 hardware \u2192 cluster", f: "从集团总部到车间螺丝的层级图", s: "应用 → 框架 → 编译器/Runtime → 库 → 驱动 → 硬件 → 集群" },
      { id: "deepseek-case", t: "DeepSeek：软件突破硬件限制", t_en: "DeepSeek: software beats hardware limits", f_en: "Old machines set new records through process innovation", s_en: "MLA, MoE, FP8, DualPipe, comm/compute overlap", f: "旧设备靠工艺革新跑出新纪录", s: "MLA、MoE、FP8、DualPipe、通信计算重叠" }
    ] },
  { id: "hardware", name: "GPU 硬件与集群", name_en: "GPU hardware & clusters", factory_en: "Buildings & equipment", hook_en: "Meet the workshops, machines, warehouses and roads.", factory: "厂房与设备科", color: "#1d5fd6",
    hook: "认识车间、机床、仓库和厂区道路。",
    topics: [
      { id: "gpu-arch", t: "GPU 架构：SM 与 SIMT", t_en: "GPU architecture: SMs & SIMT", f_en: "A super-factory with 108 workshops", s_en: "SM, CUDA cores, warp schedulers, CPU vs GPU", f: "一座有 108 个车间的超级工厂", s: "SM、CUDA Core、Warp 调度器、CPU vs GPU" },
      { id: "memory-hierarchy", t: "GPU 存储层次", t_en: "The GPU memory hierarchy", f_en: "Hands \u2192 workbench \u2192 workshop stockroom \u2192 central warehouse", s_en: "Registers / shared / L1 / L2 / HBM capacity & bandwidth", f: "手 → 工作台 → 车间小仓 → 厂区大仓库", s: "寄存器 / Shared / L1 / L2 / HBM 的容量与带宽" },
      { id: "tensor-core", t: "Tensor Core", t_en: "Tensor Cores", f_en: "A stamping press that punches a whole sheet at once", s_en: "Matrix multiply-accumulate (MMA); why ~10x faster than CUDA cores", f: "一次冲压一整块钢板的专用冲压机", s: "矩阵乘加单元 MMA，为什么比 CUDA Core 快一个量级" },
      { id: "low-precision", t: "数据精度：FP32 到 FP4", t_en: "Number formats: FP32 to FP4", f_en: "Scales and rulers with different ranges and markings", s_en: "FP32/TF32/BF16/FP16/FP8/FP4; exponent vs mantissa bits", f: "不同量程和刻度的秤与尺", s: "FP32/TF32/BF16/FP16/FP8/FP4，指数位 vs 尾数位" },
      { id: "interconnect", t: "NVLink、NVSwitch 与网络", t_en: "NVLink, NVSwitch & networking", f_en: "In-plant conveyors, campus highways, intercity freight", s_en: "PCIe / NVLink / NVSwitch / InfiniBand / RDMA bandwidth tiers", f: "厂内传送带、园区高速路、跨城货运", s: "PCIe / NVLink / NVSwitch / InfiniBand / RDMA 带宽层级" },
      { id: "cluster-env", t: "Linux、Docker、K8s 与 GPU", t_en: "Linux, Docker, K8s & GPUs", f_en: "Facility management: power, cubicles, shift scheduling", s_en: "NUMA affinity, GPU in containers, K8s scheduling, MIG", f: "厂房物业：水电、隔间、排班调度", s: "NUMA 亲和、容器 GPU 透传、K8s 调度、MIG 切分" },
      { id: "domestic-chips", t: "国产芯片与异构计算", t_en: "Domestic chips & heterogeneous computing", f_en: "A new brand of machine tools means re-tuning the process", s_en: "Ascend-style NPUs, software stack porting, kernel migration, accuracy alignment", f: "换一家品牌的机床，工艺要重新适配", s: "昇腾等 NPU、软件栈适配、算子迁移与精度对齐" }
    ] },
  { id: "cuda", name: "CUDA 编程模型", name_en: "CUDA programming model", factory_en: "Work orders & crews", hook_en: "How the boss hands out work and how workers group up.", factory: "工单与班组", color: "#0f8a8a",
    hook: "老板怎么派活，工人怎么分组干活。",
    topics: [
      { id: "cuda-kernel", t: "Kernel、Thread、Block、Grid", t_en: "Kernel, thread, block, grid", f_en: "One work order, thousands of workers start at once", s_en: "__global__ functions, <<<grid, block>>>, global index", f: "一张工单，成千上万工人同时开工", s: "__global__ 函数，<<<grid, block>>>，全局索引" },
      { id: "warp-simt", t: "Warp 与分支发散", t_en: "Warps & branch divergence", f_en: "Crews of 32 march in step; if some turn, the rest wait", s_en: "SIMT execution, warp divergence, warp scheduling", f: "32 人一班组齐步走，有人拐弯大家等", s: "SIMT 执行、warp divergence、warp 调度" },
      { id: "coalescing", t: "合并访存", t_en: "Memory coalescing", f_en: "One forklift trip moves a whole shelf row", s_en: "Neighbor threads read neighbor addresses; 128B transactions; AoS vs SoA", f: "一次叉车搬走一整排货架", s: "相邻线程访问相邻地址，128B 事务，AoS vs SoA" },
      { id: "shared-memory", t: "Shared Memory 与 Bank 冲突", t_en: "Shared memory & bank conflicts", f_en: "32 drawers on the workbench; crowd one and you queue", s_en: "__shared__, tile reuse, bank conflicts and padding", f: "车间工作台的 32 个抽屉，挤同一个就排队", s: "__shared__、分块复用、bank conflict 与 padding" },
      { id: "occupancy", t: "Occupancy 与延迟隐藏", t_en: "Occupancy & latency hiding", f_en: "Keep many crews in a workshop; whoever waits for parts steps aside", s_en: "Register/shared limits, occupancy math, hiding memory latency", f: "车间同时排满多个班组，谁等料谁让开", s: "寄存器/Shared 限制、occupancy 计算、隐藏访存延迟" },
      { id: "streams-async", t: "Stream 与异步并发", t_en: "Streams & async concurrency", f_en: "Several lines run at once; loading overlaps machining", s_en: "CUDA streams, async copies, pinned memory, events", f: "多条流水线同时开工，装卸和加工并行", s: "CUDA Stream、异步拷贝、pinned memory、Event 计时" },
      { id: "reduction", t: "并行归约", t_en: "Parallel reduction", f_en: "Head counts rolled up: crew lead \u2192 foreman \u2192 plant manager", s_en: "Tree reduction, warp shuffle, atomics", f: "层层汇总报数：班组长 → 车间主任 → 厂长", s: "树形归约、warp shuffle、原子操作" }
    ] },
  { id: "kernels", name: "高性能算子", name_en: "High-performance kernels", factory_en: "Tooling & die shop", hook_en: "Custom molds for the most common products.", factory: "工装与模具车间", color: "#7a3fd1",
    hook: "为最常见的产品打造专用模具。",
    topics: [
      { id: "gemm", t: "GEMM 矩阵乘优化之路", t_en: "The road to a fast GEMM", f_en: "From carrying bricks one by one to lifting whole pallets", s_en: "naive \u2192 tiling \u2192 register blocking \u2192 vectorization \u2192 Tensor Cores", f: "从一块一块搬砖到整托盘吊装", s: "naive → tiling → 寄存器分块 → 向量化 → Tensor Core" },
      { id: "kernel-fusion", t: "算子融合", t_en: "Kernel fusion", f_en: "One-stop processing: parts never go back to the warehouse", s_en: "Fewer HBM round-trips and launches; Bias+GELU fusion", f: "一站式加工，半成品不回大仓库", s: "减少 HBM 往返和 launch，Bias+GELU 融合" },
      { id: "flash-attention", t: "FlashAttention", t_en: "FlashAttention", f_en: "Never spread out the giant sheet; work tile by tile", s_en: "Tiling + online softmax, IO-aware, O(N) memory", f: "不摊开整张大表，分块边算边汇总", s: "tiling + online softmax，IO 感知，O(N) 显存" },
      { id: "triton", t: "Triton Kernel 开发", t_en: "Writing Triton kernels", f_en: "Assemble custom molds from standard modules", s_en: "Program per block; threads and memory handled for you", f: "用标准模块拼装专用模具", s: "以 block 为单位编程，自动处理线程与访存" },
      { id: "moe-kernels", t: "MoE 与 KV Cache 算子", t_en: "MoE & KV-cache kernels", f_en: "A sorting center routing parts to expert stations", s_en: "Token permutation, grouped GEMM, KV writes, comm fusion", f: "分拣中心：把零件送到对应专家工位", s: "token 重排、Grouped GEMM、KV 写入、通信融合" }
    ] },
  { id: "profiling", name: "性能分析", name_en: "Profiling", factory_en: "Quality control & stopwatch", hook_en: "No guessing: let the stopwatch and the check-up report talk.", factory: "质检科与秒表", color: "#c2410c",
    hook: "不靠猜，用秒表和体检报告说话。",
    topics: [
      { id: "pytorch-profiler", t: "PyTorch Profiler", t_en: "PyTorch Profiler", f_en: "Put a timing tag on every step", s_en: "Op time, CPU/GPU timeline, reading traces", f: "给每道工序贴计时标签", s: "算子耗时、CPU/GPU 时间线、trace 阅读" },
      { id: "nsight-systems", t: "Nsight Systems", t_en: "Nsight Systems", f_en: "Plant-wide CCTV: who is busy, who is waiting", s_en: "System timeline, idle gaps, syncs, overlap", f: "全厂监控录像：谁在忙，谁在等", s: "系统级时间线、空泡、同步、通信重叠" },
      { id: "nsight-compute", t: "Nsight Compute", t_en: "Nsight Compute", f_en: "A full medical check-up for one machine", s_en: "Kernel metrics: throughput, occupancy, memory, stall reasons", f: "对单台机床做全面体检", s: "kernel 级指标：吞吐、occupancy、访存、stall 原因" },
      { id: "optimization-method", t: "CUDA 优化方法论", t_en: "CUDA optimization methodology", f_en: "Improve with discipline: attack the biggest loss first", s_en: "APOD, bottleneck classes, checklist, correctness", f: "改善有章法：先抓最大损失", s: "APOD、瓶颈分类、优化清单、正确性验证" },
      { id: "observability", t: "训练可观测性", t_en: "Training observability", f_en: "Wall screens and alarm lights on the shop floor", s_en: "Metrics / logs / traces; loss, throughput, GPU health", f: "车间监控大屏和报警灯", s: "指标 / 日志 / trace，loss、吞吐、GPU 健康监控" }
    ] },
  { id: "memory", name: "显存优化", name_en: "GPU memory optimization", factory_en: "Warehouse management", hook_en: "The warehouse is only so big; how to fit a giant job.", factory: "仓库管理部", color: "#b45309",
    hook: "仓库就这么大，怎么塞下超大的活。",
    topics: [
      { id: "memory-breakdown", t: "显存都去哪了", t_en: "Where does GPU memory go?", f_en: "Warehouse inventory: materials, WIP and ledgers", s_en: "Params, grads, optimizer states, activations; the 16\u03a6 rule", f: "仓库盘点：原料、半成品、账本各占多少", s: "参数、梯度、优化器状态、激活值，16Φ 规则" },
      { id: "mixed-precision", t: "混合精度与 Loss Scaling", t_en: "Mixed precision & loss scaling", f_en: "A cheap small-range scale: weigh in bulk, divide back", s_en: "FP16/BF16 compute + FP32 master weights, dynamic loss scale", f: "便宜的小量程秤：批量称重再除回去", s: "FP16/BF16 计算 + FP32 主权重，动态 loss scale" },
      { id: "zero", t: "ZeRO 零冗余优化", t_en: "ZeRO: zero redundancy optimizer", f_en: "Each plant keeps one share of the tools and borrows the rest", s_en: "ZeRO-1/2/3 shard optimizer states, grads, params", f: "每个分厂只保管一份工具，用时再借", s: "ZeRO-1/2/3 切分优化器、梯度、参数" },
      { id: "fsdp", t: "FSDP 全分片数据并行", t_en: "FSDP: fully sharded data parallel", f_en: "Parts stored apart, assembled just before work", s_en: "All-gather params, reduce-scatter grads, wrapping policy", f: "零件分散存放，开工前临时拼齐", s: "all-gather 参数、reduce-scatter 梯度、wrap 策略" },
      { id: "recompute", t: "激活重计算", t_en: "Activation recomputation", f_en: "Don't stockpile WIP; remake it when rework needs it", s_en: "Trade compute for memory; selective recompute", f: "不囤半成品，返修时再现做一遍", s: "用计算换显存，选择性重计算" },
      { id: "offload", t: "CPU/NVMe Offload", t_en: "CPU/NVMe offload", f_en: "Out of floor space? Rent an outside warehouse", s_en: "ZeRO-Offload / Infinity and the bandwidth cost", f: "车间放不下，租外面的仓库", s: "ZeRO-Offload / Infinity，带宽代价" }
    ] },
  { id: "parallel", name: "分布式并行", name_en: "Distributed parallelism", factory_en: "Multi-plant cooperation", hook_en: "When one plant can't hold it, split it across many.", factory: "多工厂协作", color: "#15803d",
    hook: "一座工厂装不下，就拆给很多座工厂。",
    topics: [
      { id: "data-parallel", t: "数据并行 DP / DDP", t_en: "Data parallelism: DP / DDP", f_en: "Open identical branch plants, each takes a batch of orders", s_en: "Replicate the model, split data, all-reduce gradients", f: "开多个一模一样的分厂，各做一批订单", s: "复制模型、切分数据、All-Reduce 梯度" },
      { id: "tensor-parallel", t: "张量并行 TP", t_en: "Tensor parallelism (TP)", f_en: "Several workers cut different parts of one big steel sheet", s_en: "Megatron column / row splits, intra-layer communication", f: "一块大钢板，几个人同时切不同部分", s: "Megatron 列切 / 行切，层内通信" },
      { id: "pipeline-parallel", t: "流水线并行 PP", t_en: "Pipeline parallelism (PP)", f_en: "An assembly line; each station does a few steps", s_en: "Layer split, bubbles, GPipe, 1F1B, interleaving", f: "装配流水线，每站负责几道工序", s: "按层切分、bubble、GPipe、1F1B、交错调度" },
      { id: "sequence-parallel", t: "序列并行与长上下文", t_en: "Sequence parallelism & long context", f_en: "Weave a very long cloth in segments; seams must match", s_en: "SP / CP / Ring Attention, long-context training", f: "超长布匹分段织，接缝处要对齐", s: "SP / CP / Ring Attention、长上下文训练" },
      { id: "expert-parallel", t: "专家并行 EP 与 MoE", t_en: "Expert parallelism (EP) & MoE", f_en: "Specialist stations: each item visits only 2 experts", s_en: "Routing, load balancing, all-to-all", f: "专科工位：每件货只送 2 个专家处理", s: "路由、负载均衡、All-to-All" },
      { id: "hybrid-parallel", t: "3D / 5D 混合并行", t_en: "3D / 5D hybrid parallelism", f_en: "Group org design: plants, lines, stations", s_en: "Combining DP\u00d7TP\u00d7PP\u00d7EP\u00d7CP and how to configure it", f: "集团组织架构：分厂、产线、工位怎么搭", s: "DP×TP×PP×EP×CP 的组合与配置原则" }
    ] },
  { id: "comm", name: "集合通信", name_en: "Collective communication", factory_en: "Logistics dispatch center", hook_en: "How plants ship goods to each other efficiently.", factory: "物流调度中心", color: "#0369a1",
    hook: "分厂之间怎么高效地互相送货。",
    topics: [
      { id: "collectives", t: "集合通信原语", t_en: "Collective communication primitives", f_en: "Standard shipping patterns: broadcast, gather, swap", s_en: "Broadcast, Reduce, All-Reduce, All-Gather, Reduce-Scatter, All-to-All", f: "几种标准的物流方式：广播、汇总、互换", s: "Broadcast、Reduce、All-Reduce、All-Gather、Reduce-Scatter、All-to-All" },
      { id: "ring-tree", t: "Ring 与 Tree 算法", t_en: "Ring & tree algorithms", f_en: "Relay around a ring vs reporting up a hierarchy", s_en: "Ring all-reduce 2(N-1)/N bandwidth; tree for low latency", f: "环形接力 vs 层层上报", s: "Ring All-Reduce 2(N-1)/N 带宽，Tree 低延迟" },
      { id: "nccl", t: "NCCL 深度剖析与调优", t_en: "NCCL deep dive & tuning", f_en: "The logistics company's dispatch system and switches", s_en: "Topology detection, channels, LL/LL128/Simple, env vars", f: "物流公司的调度系统和配置开关", s: "拓扑发现、channel、协议 LL/LL128/Simple、环境变量" },
      { id: "comm-overlap", t: "梯度分桶与通信重叠", t_en: "Gradient bucketing & overlap", f_en: "Ship as you produce; don't wait for everything", s_en: "Buckets, comm/compute overlap, hiding comm behind backward", f: "边生产边发货，不等全部做完", s: "bucket、计算通信重叠、把通信藏进反向计算" },
      { id: "cluster-network", t: "千卡集群网络", t_en: "Networks for 1000-GPU clusters", f_en: "City-scale logistics: trunks, hubs, traffic jams", s_en: "Fat tree, rail-optimized, topology-aware, stragglers", f: "城市级物流网：干线、枢纽、拥堵", s: "胖树、rail 优化、拓扑感知、慢节点" }
    ] },
  { id: "runtime", name: "编译器与 Runtime", name_en: "Compiler & runtime", factory_en: "Automated production line", hook_en: "Turn hand-written orders into one-click automation.", factory: "自动化产线", color: "#4338ca",
    hook: "把人工逐步派单，变成一键自动化。",
    topics: [
      { id: "eager-overhead", t: "PyTorch 执行模型与调度开销", t_en: "PyTorch execution & launch overhead", f_en: "The foreman writes a separate order for every step", s_en: "Eager mode, dispatcher, CPU launch-bound", f: "工长每道工序都单独下一张单", s: "eager 模式、dispatcher、CPU launch bound" },
      { id: "torch-compile", t: "torch.compile", t_en: "torch.compile", f_en: "A process engineer re-plans the whole workflow", s_en: "Dynamo capture, AOTAutograd, Inductor \u2192 Triton", f: "工艺工程师把整套流程重新编排", s: "Dynamo 抓图、AOTAutograd、Inductor 生成 Triton" },
      { id: "cuda-graph", t: "CUDA Graph", t_en: "CUDA Graphs", f_en: "Record a whole routine once, replay with one button", s_en: "Capture / replay, no launch overhead, static shapes", f: "把一整套动作录下来，一键重放", s: "capture / replay，消除 launch 开销，静态形状" },
      { id: "runtime-ideas", t: "AI Runtime 优化思想", t_en: "AI runtime design principles", f_en: "General rules of a factory management system", s_en: "Async, batching, static shapes, memory pools, layered scheduling", f: "工厂管理系统的通用原则", s: "异步、批处理、静态化、内存池、分层调度" }
    ] },
  { id: "data", name: "数据与 I/O", name_en: "Data & I/O", factory_en: "Raw-material supply chain", hook_en: "If raw materials stop, even the fastest machine idles.", factory: "原料供应链", color: "#a16207",
    hook: "原料断供，再快的机器也得停。",
    topics: [
      { id: "dataloader", t: "高效数据加载", t_en: "Efficient data loading", f_en: "Materials prepared ahead and delivered to the machine", s_en: "Worker processes, pin_memory, prefetch, keep GPUs fed", f: "原料提前备好，送到机床边", s: "多进程 worker、pin_memory、预取、GPU 不挨饿" },
      { id: "data-format", t: "数据存储与格式", t_en: "Data storage & formats", f_en: "How to pack raw materials so they move easily", s_en: "Pre-tokenized binaries, mmap, Parquet, WebDataset, packing", f: "原料怎么打包最好搬", s: "预分词二进制、mmap、Parquet、WebDataset、序列打包" },
      { id: "checkpoint", t: "Checkpoint 保存与加载", t_en: "Checkpoint save & load", f_en: "Snapshot production progress regularly", s_en: "Sharded saves, async saves, frequency trade-offs", f: "定期给生产进度拍快照存档", s: "分片保存、异步保存、保存频率权衡" }
    ] },
  { id: "reliability", name: "稳定性与高可用", name_en: "Stability & high availability", factory_en: "Safety department", hook_en: "1000 machines running for a month: failures are normal.", factory: "安全生产部", color: "#be123c",
    hook: "千台机器跑一个月，坏机器是常态。",
    topics: [
      { id: "training-stability", t: "训练稳定性", t_en: "Training stability", f_en: "Product quality suddenly wobbles; find out why", s_en: "Loss spikes, NaN, grad clipping, warmup, numeric debugging", f: "产品质量突然波动，要找原因", s: "loss spike、NaN、梯度裁剪、warmup、数值排查" },
      { id: "high-availability", t: "大规模训练高可用", t_en: "High availability at scale", f_en: "A machine breaks, the line keeps going: spares, snapshots, auto-restart", s_en: "Failure detection, fast restart, elastic training, stragglers", f: "机器坏了产线不停：备机、快照、自动恢复", s: "故障检测、快速重启、弹性训练、慢节点隔离" }
    ] },
  { id: "inference", name: "LLM 推理系统", name_en: "LLM inference systems", factory_en: "Order fulfillment center", hook_en: "The model is built; now take orders and deliver on time.", factory: "接单交付中心", color: "#0e7490",
    hook: "模型造好了，开门接单、按时交货。",
    topics: [
      { id: "inference-arch", t: "推理系统架构：Prefill 与 Decode", t_en: "Inference architecture: prefill & decode", f_en: "First read the order, then emit products one by one", s_en: "Prefill compute-bound, decode memory-bound, engine components", f: "先读懂订单，再一件一件吐出成品", s: "Prefill 计算受限、Decode 访存受限，推理引擎组成" },
      { id: "continuous-batching", t: "Continuous Batching 与调度", t_en: "Continuous batching & scheduling", f_en: "A banquet where a freed seat is refilled at once", s_en: "Iteration-level scheduling, chunked prefill, preemption", f: "流水席：吃完一位立刻补座，不等整桌", s: "iteration 级调度、chunked prefill、抢占" },
      { id: "kv-cache", t: "KV Cache", t_en: "KV cache", f_en: "Keep notes on what you've read so you never re-read", s_en: "KV memory formula, MQA/GQA/MLA, quantization", f: "把已经读过的订单笔记存起来，不用重读", s: "KV 显存公式、MQA/GQA/MLA 压缩、量化" },
      { id: "paged-attention", t: "PagedAttention 与前缀缓存", t_en: "PagedAttention & prefix caching", f_en: "Rent warehouse space by the cell, not whole shelf rows", s_en: "Block tables, fragmentation, prefix caching, vLLM", f: "仓库按格子出租，不必预留整排货架", s: "块表、显存碎片、prefix caching、vLLM" },
      { id: "speculative-decoding", t: "推测解码", t_en: "Speculative decoding", f_en: "The apprentice guesses ahead, the master checks in one pass", s_en: "Draft + verify, acceptance rate, EAGLE / MTP", f: "学徒先猜几步，师傅一次批改", s: "draft + verify，接受率，EAGLE / MTP" },
      { id: "pd-disaggregation", t: "PD 分离", t_en: "Prefill/decode disaggregation", f_en: "Order intake and production in separate buildings", s_en: "Separate prefill / decode pools, KV transfer", f: "接单部和生产部分开两栋楼", s: "Prefill / Decode 分池部署，KV 传输" },
      { id: "moe-inference", t: "MoE 推理与未来 Runtime", t_en: "MoE inference & future runtimes", f_en: "Expert stations spread across plants; balance the dispatch", s_en: "Large EP, load balancing, redundant experts, trends", f: "专家工位跨厂分布，派单要均衡", s: "大 EP、负载均衡、冗余专家、未来趋势" }
    ] },
  { id: "frontier", name: "前沿与实战", name_en: "Frontier & practice", factory_en: "New product lines & training ground", hook_en: "New processes, hands-on drills, and job interviews.", factory: "新产品线与练兵场", color: "#57534e",
    hook: "新工艺、实战演练和求职面试。",
    topics: [
      { id: "rlhf", t: "RLHF 与 DPO 训练", t_en: "RLHF & DPO training", f_en: "Apprentice makes, inspector scores, improve by score", s_en: "PPO's four models, DPO, mixed train+generate systems", f: "学徒做件、质检员打分、按分改进", s: "PPO 四模型、DPO、训练与生成混合的系统挑战" },
      { id: "projects", t: "动手项目路线图", t_en: "Hands-on project ladder", f_en: "Training ground: from one machine to a 1000-GPU cluster", s_en: "Projects to build yourself, with goals, steps and acceptance checks", f: "练兵场：从单台机床到千卡集群", s: "自己动手的项目阶梯：目标、步骤与验收标准" },
      { id: "interview", t: "AI Infra 岗位与面试", t_en: "AI Infra jobs & interviews", f_en: "Factory entrance exam: what's tested and how to answer", s_en: "Skill stack, frequent questions, answer frameworks", f: "进厂考核：考什么，怎么答", s: "岗位能力栈、高频面试题、回答框架" }
    ] }
];
