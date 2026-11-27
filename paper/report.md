# 分布式 MoE 训练中的动态专家与样本放置机制研究

## 摘要

分布式 MoE 训练中的专家拉取、专家复制和样本放置分别改变通信对象、计算容量和跨节点路径。本文以训练关键路径上的暴露等待为尺度，比较三种机制的收益、调整成本和适用条件，并提出按主导瓶颈选择放置动作的框架。在合成路由轨迹中，样本放置降低了高局部性场景的跨节点 token 数；热点快速漂移时，使用上一窗口信息的代价感知策略的成本代理高于固定布局（1011.68 对 847.42）。据此设计固定轨迹对照与端到端训练验证，分别检验放置动作的单步净收益和达到相同目标质量的训练总时间。

**关键词：** 混合专家模型；分布式训练；专家并行；All-to-All；动态专家放置；样本放置；Scale-out

## 1. 引言与技术背景

### 1.1 分布式 MoE 训练的通信瓶颈

混合专家模型（Mixture-of-Experts, MoE）通过路由器为每个 token 选择 Top-1 或 Top-2 个专家，使模型在不按比例增加单 token 计算量的情况下扩大参数规模。在专家并行中，不同 GPU 保存不同专家。当 token 所在设备与目标专家不一致时，系统发送隐藏状态，执行专家计算，再将结果送回原来的计算流。反向阶段沿专家路由回传输入梯度；存在专家副本时，参数梯度按具体并行方案汇总或同步。在专家并行下，前向的 token 分发与结果回收通常各涉及一次 All-to-All，专家计算位于两次交换之间。 NetMoE 指出，一个 MoE 层的一次前向与反向迭代可能涉及四次 All-to-All [3]。

在 Scale-out 集群中，机内 NVLink、NVSwitch 或 PCIe 与跨节点链路的带宽和延迟不同，动态路由又使通信矩阵随输入变化。跨节点通信和专家排队都会增加关键路径等待；专家容量受限时，系统还会丢弃超过容量的 token。Janus 在 16 与 32 张 A100 的多组 MoE 训练实验中报告，All-to-All 通信时间占单次迭代时间的 38.5%–68.4% [1]。

### 1.2 静态专家放置的局限性

固定专家位置时，样本与目标专家的位置不匹配会增加跨节点搬运，热门专家的访问集中则造成计算排队和容量压力。扩大容量可以减少 token 丢弃，但也可能增加填充和无效计算；提高负载均衡辅助损失的权重也可能影响专家分工。FlexMoE 的 Swin-MoE 实验中，均衡损失系数从 0 调到 0.05 后，GPU 利用率由 18.77% 升至 63.30%，Top-5 准确率由 94.588% 降至 93.981% [2]。

提高网络带宽能缓解传输等待；路由均衡能分摊专家负载。固定布局留下了一个独立问题：如何随路由与热点变化重新匹配样本位置和专家资源？

### 1.3 动态放置机制与性能影响因素

Janus 按需拉取专家权重；FlexMoE 和 SYMI 调整专家实例数量或位置；NetMoE 根据同一样本中 token 的路由偏好调整样本节点和设备归属。调整会占用权重搬运、状态同步、映射维护、在线求解和显存资源，其中未与计算重叠的部分进入关键路径。

在不同的路由局部性、专家热点和调整窗口下，专家拉取、专家复制与样本放置各自可以减少哪一类关键路径等待？图 1 给出分布式 MoE 训练的通信路径与放置选择。

![图 1 原有矢量图](latex/figures/figure1.svg)

图 1　分布式 MoE 训练系统与动态放置研究主线。面板 (a) 为拓扑示意，面板 (b) 分别列出 Janus 的迭代时间占比与 SYMI 的专家热度变化，面板 (d) 为放置决策设想。根据 Janus [1]、NetMoE [3]、SYMI [4] 等文献整理绘制。

## 2. 动态放置机制的研究进展与比较

### 2.1 基于专家拉取的数据中心化训练

Janus [1] 保留数据在原工作设备上，按需拉取路由所需的专家权重。缓存、机内共享和预取可提高复用率，拓扑优先级与异步任务可重叠通信和计算。当交换权重比交换 token 激活量更低，且拉取与拷贝引入的暴露等待小于节省的传输等待时，这种方式更有利。

在 32 张 A100 上，Janus 报告最多 16 倍流量减少和 2.06 倍迭代加速 [1]。反向阶段仍将专家梯度送回权重持有端。专家尺寸、批次与序列长度、权重复用和缓存命中率共同决定两种通信方式的代价；当权重传输代价与 token 交换接近时，应比较两种方式实际暴露的等待。

### 2.2 面向负载均衡的动态专家放置

FasterMoE、FlexMoE 和 SYMI 面向热门专家造成的计算、容量和排队压力。FasterMoE 用性能模型和 DDL-Roofline 判断何时为热门专家设置影子副本，并将 All-to-All 和专家计算拆成可重叠的任务 [5]。FlexMoE 支持扩展、收缩和迁移，通过增加热门专家副本分摊 token。在 64 张 A100 上，FlexMoE 相对 DeepSpeed 平均加速 1.70 倍、最高 2.10 倍，相对 FasterMoE 平均 1.30 倍、最高 1.45 倍 [2]。扩张需要分发权重和同步副本梯度，迁移还可能涉及优化器状态。热点持续时间决定这些成本能否由后续收益摊销。

SYMI 的 16 GPU GPT-Small 实验中，容量系数为 1、2、4 时，token 接纳率分别为 44.90%、65.56%、74.91%，达到目标 loss 分别需要 618、527、478 次迭代，前向延迟为 455.41、506.77、571.42 ms [4]。在该设置中，提高容量系数增加了前向延迟，同时提高了 token 接纳率并减少了达到目标 loss 所需的迭代。

SYMI 将优化器状态静态分片，按专家热度调整 GPU 上的权重和实例，并在常规优化器更新时分发专家权重。副本仍需汇总梯度。其联合机制在 16 张 A100 上将 GPT-Small 达到 loss 4.0 的时间从 DeepSpeed 的 147.84 分钟降至 102.68 分钟；论文报告其相对 DeepSpeed 和 FlexMoE 分别缩短 30.5% 和 25.9%，并报告 token 丢弃量相对对照系统减少 43%–69% [4]。

### 2.3 基于路由局部性的动态样本放置

NetMoE [3] 根据同一样本中 token 的路由偏好，先确定样本节点，再选择节点内设备。NetMoE 将新设备归属并入当前层的 All-to-All Gather，使专家输出直接到达新位置；优化目标同时包含当前层 Gather 与下一层 Scatter。

NetMoE 使用 expert residual inlining，在 Scatter 之后、Gather 之前执行残差加法，以保留 Transformer 的残差语义。样本放置求解使用加权二分图匹配，Kuhn–Munkres（KM）算法在 CPU 后台运行，与 Scatter 和专家计算重叠。主要开销来自集合通信目的地重定向、索引和残差映射维护，以及匹配求解。

在 4 节点、32 张 A800-SXM4 GPU（40 GB）的训练试验中，按 50 次迭代取均值，NetMoE 相对 FastMoE、FasterMoE 和 SmartMoE 的最高加速分别为 1.67、1.37 和 1.33 倍 [3]。在另一项 MoE-GPT-S、16 GPU、I/J=2 的求解器对照中，KM 和 PuLP 分别耗时 0.08 和 42.8 ms [3]。样本放置利用路由局部性和机内外链路差异减少跨节点通信，同时维护样本、序列、残差和微批之间的对应关系。

### 2.4 不同动态放置机制的综合比较

专家拉取改变通信对象，专家复制增加热门专家的计算位置，样本放置调整 token 与专家的拓扑映射。通信调度可以与放置机制组合，用来改变既有通信的顺序、竞争和重叠。图 2 对比四项工作的决策、执行和状态成本。

![图 2 原有矢量图](latex/figures/figure2.svg)

图 2　Janus、FlexMoE、SYMI 与 NetMoE 的主要执行流程。Janus 中 EC 表示 expert-centric，DC 表示 data-centric。根据文献 [1–4] 整理绘制。

路由局部性描述同一样本内 token 的专家选择关联，网络局部性描述样本位置与目标专家的拓扑邻近。跨节点传输主导等待时，优先评估样本放置；持续性热点造成专家排队时，优先评估专家复制。比较时分别核算跨节点通信、专家计算和副本同步，确认节省落在训练关键路径上。

当节省的关键路径时间超过未被重叠隐藏的求解、搬运、同步与切换成本，且局部性或热点持续足够久时，重新放置才有净收益。SmartMoE、Tutel、Lina 和 Parm 分别提供可与放置配合的并行或通信调度手段 [6–9]；路由快速变化时，可把固定布局下的调度优化和重新放置作为对照。

表 1　动态放置机制的适用条件与调整成本

| 类别 | 代表工作 | 改变对象 | 主要瓶颈 | 收益来源 | 新增成本 | 适用条件 |
|---|---|---|---|---|---|---|
| 数据中心化专家拉取 | Janus [1] | 专家权重与缓存位置 | token 跨节点搬运 | 用权重拉取替代部分 token 交换 | 权重搬运、缓存、拷贝、反向梯度回传 | 权重相对 token 数据较小且可复用 |
| 动态专家复制或迁移 | FasterMoE [5]、FlexMoE [2]、SYMI [4] | 热门专家副本和状态布局 | 专家计算或容量热点 | 增加热门专家的计算槽位 | 显存、权重更新、梯度同步、状态管理 | 热点持续，同步预算和显存充足 |
| 动态样本放置 | NetMoE [3] | 样本的节点或设备归属 | 跨节点网络路径 | 改善 token 与专家的网络局部性 | Gather 重定向、下一层 Scatter 联动、求解和映射维护 | 路由局部性明显、机内外带宽差异大 |
| 通信调度与并行优化 | SmartMoE [6]、Tutel [7]、Lina [8]、Parm [9] | 调度、并行策略；专家放置（SmartMoE） | 既有通信的暴露等待 | 调整并行策略、通信竞争和重叠 | 切分、候选搜索和控制开销 | 布局不宜频繁改变，或与放置配合执行 |

## 3. 动态放置机制面临的关键挑战

### 3.1 动态路由与专家负载变化的适应性

上一窗口的专家热度与样本路由模式可能在不同时间尺度上变化。更新过慢会滞后，逐窗口重排又会引入求解和状态更新成本。按样本统计专家选择，按拓扑记录跨节点访问，按窗口汇总专家负载。在同一工作负载上比较不同窗口长度下的信号持续性，可以为触发条件提供依据。

### 3.2 动态调整收益与重配置成本的权衡

样本放置产生求解、索引维护和通信重定向开销；副本扩张产生权重分发与梯度同步开销；专家拉取依赖按需获取与缓存。各项工作采用不同的评测口径，需要在同一观察窗口内估计它们缩短的等待及各自未被隐藏的开销。容量或接纳规则改变时，提高接纳率可能增加单步计算量，同时减少达到相同目标质量所需的步数。

### 3.3 通信局部性与专家负载的协同优化

样本放置减少跨节点字节后，专家计算仍可能主导单步时间；专家复制分摊负载后，副本同步又可能形成新的等待。协同决策需要在同一窗口内分开估计网络传输、专家计算和调整开销。

## 4. 未来研究方向与个人思考

### 4.1 面向主导性能瓶颈的自适应放置框架

每个决策窗口统计跨节点 All-to-All 暴露等待、专家负载、样本路由局部性、热点持续时间和可用显存。若网络路径主导，评估样本放置；若持续热点造成专家排队，评估专家复制；若权重体积较小且可复用，评估专家拉取。固定布局保留为基线和备选动作，通信调度与流水线可与这些动作组合。

### 4.2 考虑动态调整成本的策略选择

拟采用的选择规则为：当目标窗口预计减少的关键路径等待超过无法被计算隐藏的在线求解、状态同步、数据搬运和切换成本，且局部性或热点能够持续时，执行重配置；其他窗口保持当前布局。

拟为触发和回退设置独立门槛：净收益连续达到触发门槛时重排样本或扩展副本，持续低于回退门槛时恢复布局。通过与无门槛规则对照，检验门槛对切换频率和净收益的影响。

### 4.3 实验设计与验证方法

拟开展的控制变量测试固定 MoE 模型、Top-k、硬件拓扑、路由轨迹、通信调度和 token 接纳规则，对照固定布局、样本放置与专家复制的单步表现。交叉改变路由局部性和热点持续性，并测试不同触发频率或门槛。

端到端训练对照让路由和模型状态随训练更新，按预设策略调整专家容量，记录 token 丢弃率、每步同步开销，以及达到相同目标 loss 或质量所需的总时间。两层测试均记录平均和 P95 单步时间、All-to-All 暴露等待、专家负载、跨节点字节、重配置与同步开销、峰值显存及样本与序列语义的正确性。若跨节点字节减少或峰值专家负载下降，但单步时间未改善，则分解通信、计算、重配置和尾部等待，定位未缩短的关键路径。

合成轨迹仿真使用 2 个节点、4 张逻辑 GPU 和 8 个专家，比较固定布局（Keep）、样本放置、专家复制，以及按上一窗口信息在三者间选择的代价感知策略（Cost-aware）。每组记录 12 个窗口。成本代理以相对单位合计双向通信、峰值 GPU token 负载和重配置开销。该模型用于比较放置动作，实际训练的通信与计算重叠由端到端试验测量。

高局部性场景下，样本放置将每窗口跨节点 token 均值从 256 降至 50.67；三个随机种子的样本—专家计数相同，只改变 token 顺序。稳定热点场景下，专家复制将每窗口峰值 GPU 负载从 290.92 降至 191.86 个 token，并新增 11.57 个相对单位的重配置开销。热点快速漂移时，Cost-aware 在可决策窗口均选择样本放置，三个随机种子的平均成本代理为 1011.68，固定布局为 847.42。每窗口多出 99 个跨节点 token，通信代理增加 158.40，重配置增加 5.86，专家计算项相同。

## 5. 结论

动态放置应按训练关键路径上的主要等待选择动作，并计入重配置成本。合成轨迹中，热点快速漂移时，沿用上一窗口信息的策略使成本代理高于固定布局。下一步可在相同快速漂移轨迹上，对比有无持续性门槛时的切换次数和成本代理。

## AI 使用及其代码仓库说明

文献检索、证据整理、语言润色和合成轨迹仿真整理使用了生成式 AI。作者负责论文技术内容、引用信息、实验条件、机制图绘制和初稿书写。代码与绘图材料见 [项目仓库](https://github.com/HOLY0305/Next-generation-internet-technology-class)。

## 参考文献

[1] LIU J, WANG J H, JIANG Y. Janus: A unified distributed training framework for sparse mixture-of-experts models[C]//ACM SIGCOMM 2023. New York: ACM, 2023: 486–498. [DOI: 10.1145/3603269.3604869](https://doi.org/10.1145/3603269.3604869).

[2] NIE X, MIAO X, WANG Z, et al. FlexMoE: Scaling large-scale sparse pre-trained model training via dynamic device placement[J]. Proceedings of the ACM on Management of Data, 2023, 1(1): 110:1–110:19. [DOI: 10.1145/3588964](https://doi.org/10.1145/3588964).

[3] LIU X, WANG Y, FU F, et al. NetMoE: Accelerating MoE training through dynamic sample placement[C]//International Conference on Learning Representations. 2025. [ICLR](https://proceedings.iclr.cc/paper_files/paper/2025/hash/e0c256700465c158de71081b4cf5e8c3-Abstract-Conference.html).

[4] SKIADOPOULOS A, ZHAO M, GANDHI S, et al. SYMI: Efficient mixture-of-experts training via model and optimizer state decoupling[C]//23rd USENIX Symposium on Networked Systems Design and Implementation. 2026: 75–92. [USENIX](https://www.usenix.org/conference/nsdi26/presentation/skiadopoulos).

[5] HE J, ZHAI J, ANTUNES T, et al. FasterMoE: Modeling and optimizing training of large-scale dynamic pre-trained models[C]//Proceedings of the 27th ACM SIGPLAN Symposium on Principles and Practice of Parallel Programming. New York: ACM, 2022: 120–134. [DOI: 10.1145/3503221.3508418](https://doi.org/10.1145/3503221.3508418).

[6] ZHAI M, HE J, MA Z, et al. SmartMoE: Efficiently training sparsely-activated models through combining offline and online parallelization[C]//2023 USENIX Annual Technical Conference. 2023: 961–975. [USENIX](https://www.usenix.org/conference/atc23/presentation/zhai).

[7] HWANG C, CUI W, XIONG Y, et al. Tutel: Adaptive mixture-of-experts at scale[C]//Proceedings of Machine Learning and Systems. 2023, 5. [MLSys](https://proceedings.mlsys.org/paper_files/paper/2023/hash/5616d34cf8ff73942cfd5aa922842556-Abstract-mlsys2023.html).

[8] LI J, JIANG Y, ZHU Y, et al. Accelerating distributed MoE training and inference with Lina[C]//2023 USENIX Annual Technical Conference. 2023: 945–959. [USENIX](https://www.usenix.org/conference/atc23/presentation/li-jiamin).

[9] PAN X, LIN W, SHI S, et al. Parm: Efficient training of large sparsely-activated models with dedicated schedules[C]//IEEE INFOCOM 2024. 2024: 1880–1889. [DOI: 10.1109/INFOCOM52122.2024.10621327](https://doi.org/10.1109/INFOCOM52122.2024.10621327).
