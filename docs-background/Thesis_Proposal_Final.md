# 面向连续制药的稀疏监督学习与可靠决策支持

> 学术学位研究生开题报告终版的脱敏 Markdown 转写。原 PDF 封面日期为 2026 年 8 月 31 日，共 22 页。封面上的个人身份、指导关系及签署字段省略，正文保留原章节、原始假设、当时的初步结果及 25 条原参考文献。PDF 断行和版式已整理，公式按原式转为 LaTeX，两张表转为 Markdown。以 [原件索引](README.md) 对应的 PDF 为准。第 6 章是开题时点的历史描述，现行进度见 [项目状态](../docs/PROJECT_STATUS.md)。

## 目录

- 第1 章 课题来源、研究目的与意义（原正文第 1 页）
- 1.1 课题来源与研究背景（原正文第 1 页）
- 1.2 研究目的与意义（原正文第 1 页）
- 第2 章 国内外研究现状及分析（原正文第 3 页）
- 2.1 连续制药过程建模与质量预测（原正文第 3 页）
- 2.2 稀疏质量监督下的半监督回归与伪标签学习（原正文第 3 页）
- 2.3 从质量预测到代理优化与过程控制（原正文第 4 页）
- 2.4 不确定性、逆优化与可靠决策（原正文第 5 页）
- 第3 章 主要研究内容（原正文第 6 页）
- 3.1 稀疏监督条件下的质量代理学习（原正文第 6 页）
- 3.2 代理优化中的历史支持与离轨风险（原正文第 6 页）
- 3.3 不确定性下的候选资格判断（原正文第 7 页）
- 第4 章 研究方案与技术路线（原正文第 8 页）
- 4.1 Stage 0：数据审计与任务定义（原正文第 8 页）
- 4.2 Stage I：教师辅助Bootstrap 监督增强（原正文第 9 页）
- 4.3 Stage II：局部候选优化与离轨诊断（原正文第 9 页）
- 4.4 Stage III：候选质量预测的不确定性校准（原正文第 11 页）
- 4.5 Stage IV：目标参数不确定性下的推荐资格判断（原正文第 11 页）
- 4.6 实证设计与研究假设（原正文第 13 页）
- 第5 章 预期目标与拟形成的成果（原正文第 15 页）
- 5.1 预期研究目标（原正文第 15 页）
- 5.2 拟体现的贡献与成果形式（原正文第 15 页）
- 第6 章 已完成工作与进度安排（原正文第 16 页）
- 6.1 已完成的研究基础（原正文第 16 页）
- 6.2 后续进度安排（原正文第 17 页）
- 参考文献（原正文第 18 页）

## 第1 章 课题来源、研究目的与意义

### 1.1 课题来源与研究背景

本研究以2024 年MSOM Data-Driven Research Challenge 发布的MSD连续片剂生产数据为实证对象。该数据来自真实连续片剂生产过程，覆盖约120 小时运行，记录约75 个过程参数、约3 亿个数据点，涉及失重式喂料、连续混合和压片等环节，并包含部分原料属性和片剂质量数据[1]。

连续制造将多个单元操作连接为连续运行的生产流程。物料由喂料、混合逐步进入压片环节，最终片剂质量不仅取决于压片时刻的设备状态，还受到上游过程状态及其历史变化的影响。与秒级采集的过程变量相比，硬度、厚度等最终质量属性主要依赖离线抽样检测，因此高频过程数据与真实质量标签之间存在明显的不对称[1,3]。

质量标签稀疏之外，历史数据用于操作优化时还面临数据支持范围的限制。历史样本只记录既有生产策略下实际执行过的操作，而优化模型会主动评价不同于历史操作的候选参数。即使候选参数本身落在历史取值范围内，它与当前生产状态组成的状态—动作组合也可能缺少历史观测支持。

由此，本文将两个问题分开处理：一是如何利用有限的真实质量信息和大量过程数据学习稳定的质量代理关系；二是当代理模型进入优化后，如何判断候选操作是否得到足够的历史数据支持，以及其名义改善能否在模型误差和决策参数不确定性下保持成立。

### 1.2 研究目的与意义

本研究拟基于连续制药历史生产数据，建立从质量预测到候选操作筛选的离线决策支持方法。研究首先利用高频过程数据缓解真实质量标签不足对代理模型训练的影响；随后，在代理模型用于操作参数搜索后，评价候选动作的历史支持程度，并结合预测误差和决策参数不确定性，判断候选是否具备推荐条件。

从方法上看，本文将预测性能与决策可靠性分开评价。代理模型在历史样本上的预测误差较小，并不意味着优化器生成的新动作同样可靠。当候选状态—动作组合偏离历史数据支持区域时，模型需要在观测较少的位置进行外推，因此有必要在点预测之外同时考察数据支持和不确定性。

从应用上看，研究输出不局限于一个名义最优的操作参数，而是同时给出候选来源、历史支持和风险信息，并允许在证据不足时保留人工复核或拒绝推荐。这样的结果更符合纯离线生产数据能够支持的结论边界，也便于后续工艺验证或受控试验进一步检验。

## 第2 章 国内外研究现状及分析

### 2.1 连续制药过程建模与质量预测

连续制药将喂料、混合、压片等单元操作连接为连续运行的生产流程，使过程变量能够被高频、持续记录。MSD 数据覆盖约120 小时连续片剂生产，包含约75 个过程参数和约3 亿个数据点，并记录部分原料属性和片剂质量信息[1]。相关长周期生产研究也表明，连续片剂制造可以在较长时间内维持受控运行[2]。但过程变量与最终质量数据并非等频获得，重量、厚度和硬度等质量属性仍主要依赖离线抽样检测，因此数据规模大并不等于监督标签充分。

连续制造同时具有跨阶段传播和时间依赖。上游喂料、混合状态随物料流向下游传递，最终质量由多个阶段共同形成。停留时间分布（residence time distribution, RTD）是描述物料传播和追踪关系的重要工具[3]；基于同一MSD 数据的实证研究还发现，上游生产中断会向下游传播，并在恢复阶段持续影响产量和质量[4]。

针对连续多阶段过程的质量预测，Cho 等提出MMP Net，按照生产阶段顺序逐步引入各阶段输入，在缺少中间质量输出的情况下学习最终质量[5]。随后，Multistage Net 进一步考虑阶段内部时序和未知lead time，通过interstage block 和注意力机制学习阶段间依赖[6]。这类工作表明，将生产顺序和过程历史纳入模型，有助于刻画连续多阶段制造中的质量形成过程。

现有多阶段模型主要解决过程结构和时序信息如何进入质量预测的问题。当真实质量标签数量明显少于可用过程窗口时，还需要进一步考虑如何利用未标注数据提高监督信息的利用效率。

### 2.2 稀疏质量监督下的半监督回归与伪标签学习

连续制药中的高频过程数据与稀疏质量标签，与半监督回归中“少量有标签样本、大量未标注样本”的设定较为接近。与分类任务不同，回归预测缺少类别概率这类直接的置信度指标，因此伪标签的可靠性判断尤为重要。

Zhang 等针对表格型半监督回归提出self and mutual teaching，通过多个学习器之间的信息交互，并利用预测方差筛选不确定性较低的伪标签[7]。Jo 等提出SimRegMatch，将不确定性筛选与基于已标注样本的伪标签校准结合起来[8] 。Kim 和Kim 则从代理建模角度提出Meta Pseudo Label Regression，利用教师—学生反馈更新教师模型，以减轻错误伪标签的累积影响[9]。

这些研究共同说明，未标注数据可以在标签有限时补充监督信息，但伪标签需要经过筛选、校准或降权，不能与真实标签等同使用。对本文而言，伪监督用于提高历史生产轨迹附近的监督密度；它并未创造替代动作下的质量观测结果，因此不能直接回答后续优化候选是否可靠。

### 2.3 从质量预测到代理优化与过程控制

过程模型的用途已由质量预测逐步扩展到过程优化、状态估计和控制。Destro 等对近年制药过程的模型化优化与控制方法进行了系统回顾，指出数据驱动模型和机理模型正在成为过程开发与运行决策的重要工具[10]。ICH Q13 及我国连续制造技术指导原则也强调连续制造中的过程监测和控制策略[24-25]。

代理模型为复杂制药过程的参数优化提供了一条计算成本较低的路径。Dan 和Ramachandran 利用机器学习代理对湿法制粒流程开展逆设计和前向优化[11]；Tsochatzidi 等将神经网络和梯度提升树代理嵌入药物过程系统的单目标和多目标优化框架[12]。这些研究表明，先以代理模型近似复杂过程，再在代理上进行参数搜索，能够提高复杂流程优化的计算效率。

另一类研究直接面向闭环控制。Vega-Zambrano 等利用动态模态分解控制（DMDc）建立数据驱动动态模型，并将其嵌入模型预测控制（MPC），用于连续制药过程中的设定值跟踪和扰动抑制[13]。这类方法能够在运行过程中获得新的系统反馈，而本文关注固定历史数据下的离线候选决策，无法通过执行新动作及时修正模型误差。

针对同一MSD 数据，Wang 等从批次异质性出发，利用多任务随机森林和contextual bandit 学习不同原料批次下的控制策略，并在新批次中根据实时反馈持续更新决策[14]。该研究说明批次间隐藏异质性会影响预测与控制；同时也凸显了本文与在线自适应方法的设定差异：在纯离线条件下，候选动作没有新的反馈可用于纠偏，因此需要额外考察其历史支持和不确定性。

### 2.4 不确定性、逆优化与可靠决策

离线决策的一个典型困难是训练数据与新策略所查询的数据分布不一致。Offline RL 研究将这种distribution shift 视为核心问题之一：当策略选择历史数据中很少出现的动作时，价值估计容易出现过度乐观，因此常采用行为约束、保守估计或模型不确定性惩罚等方式限制分布外决策[15,23]。本文不直接采用offline RL，但这一研究脉络说明，历史数据对候选动作的支持程度需要在离线优化中显式考虑。

共形预测为模型误差校准提供了较为通用的统计工具。Oliveira 等研究了非交换数据下的split conformal prediction，给出了时间序列等依赖数据条件下的覆盖分析[16]；Gibbs 和Candès 进一步讨论了任意分布变化下的在线共形推断[17]。这些结果提示，连续生产数据中的时间依赖和工况变化不能被简单视为独立同分布样本，数据划分和校准方式需要与生产分组结构相适应。

预测区间仍不能直接替代决策判断。Hullman 等指出，共形覆盖保证描述的是预测集合的统计性质，而其决策价值取决于具体目标、损失和使用方式[18]。因此，若要判断一个候选动作是否值得采用，还需要进一步考虑历史决策所反映的目标偏好及其不确定性。

逆优化提供了从历史决策反推未知目标参数的建模框架。Chan 等系统梳理了经典逆优化和数据驱动逆优化的基本结构[19]；Aswani 等研究了含噪决策数据下的逆优化估计[21]；Zattoni Scroccaro 等进一步提出适用于不一致数据的augmented suboptimality loss，用于学习能够较稳健解释历史决策的目标参数[20]。

在此基础上，Lin 等提出Conformal Inverse Optimization，不再只给出单一参数点估计，而是从历史决策中构造目标参数的不确定集合，并将其用于后续稳健决策[22]。这一思路为本文同时处理“代理模型可能有误差”和“历史决策目标并不完全可知”提供了方法基础。

现有研究已经分别覆盖连续制造过程建模、半监督回归、代理优化、在线控制、不确定性量化和逆优化等环节，但这些方法所依赖的数据条件并不相同。本文关注的是固定离线连续制药数据：一方面，真实质量标签不足限制了代理模型训练；另一方面，代理模型进入优化后会评价历史上缺少直接观测的状态—动作组合。基于这一研究边界，本文将监督增强、局部候选优化和不确定性资格判断连接起来，重点研究候选动作在现有历史证据下是否具备推荐条件。

## 第3 章 主要研究内容

本研究围绕离线连续制药数据中的两个现实问题展开：一是真实质量标签稀疏，限制质量代理模型对过程数据与最终质量关系的稳定学习；二是代理模型进入优化后会主动查询历史数据支持不足的状态—动作组合，使预测准确性不能直接等同于优化决策可靠性。围绕这两个问题，本文开展以下三方面研究。

### 3.1 稀疏监督条件下的质量代理学习

本部分研究在真实质量标签有限的条件下，如何利用大量未标注过程数据建立可用于后续优化的质量代理模型。

首先，利用历史有标签样本训练多个 Teacher 模型，并对未标注过程窗口生成伪标签，同时根据模型间分歧和 Bootstrap 预测波动评估伪标签可靠性。通过比较仅使用真实标签和加入置信加权伪标签后的预测表现，检验监督增强是否能够改善未参与训练生产分组上的质量预测表现。

其次，在相同数据划分和伪监督条件下，比较真实 Feeder—Blender—Tablet Press 工艺结构与随机阶段分组、单流时序和扁平结构等对照模型，以区分预测性能改善究竟来自监督信息增加，还是来自真实生产阶段结构本身。

本部分最终希望回答两个问题：未标注过程数据能否缓解质量标签不足，以及真实工艺阶段结构是否能够提高未见生产分组上的质量预测能力。

### 3.2 代理优化中的历史支持与离轨风险

本部分研究质量代理模型进入优化后，候选动作是否会偏离历史数据支持，以及这种偏离是否增加预测风险。

对于给定生产状态，首先在相似历史状态对应的动作范围内生成候选，并比较历史动作与名义优化候选在预测质量偏差、动作调整幅度和状态—动作支持距离方面的差异。重点考察优化是否在获得更优名义预测的同时，将候选推向历史样本较少覆盖的区域。

进一步利用训练分组内部保留的验证样本或独立校准样本，分析状态—动作支持距离与实际预测残差之间的关系，以判断历史支持程度能否作为模型误差风险的有效信号。最终外层测试分组仅用于检验该关系能否在未见生产分组上复现。

本部分重点检验：代理优化是否会在改善预测质量的同时，将候选动作推向历史数据支持较弱的区域，以及历史支持程度是否与预测误差风险相关。

### 3.3 不确定性下的候选资格判断

本部分研究在候选已经产生之后，如何判断其改善是否具有足够证据支持推荐。

首先处理模型结果的不确定性。结合模型集成分歧、Bootstrap 预测波动、状态—动作支持距离和生产工况变化，构造候选相关的不确定性尺度，并利用独立校准数据对预测误差进行校准。由此将单一质量点预测转化为候选相关的预测区间，用于判断名义质量改善在模型误差下是否仍然成立。

但即使候选的质量结果较为可信，是否值得调整操作仍取决于质量偏差、动作变化和风险之间的权衡，而这些目标的相对权重无法由质量预测模型直接给出。

历史实际动作反映了过去决策中对质量、调整幅度和风险的权衡，因此进一步通过逆优化学习一组与历史动作相容的目标参数，而不是由研究者人为固定唯一权重。

最终，同时考虑模型预测误差和目标参数不确定性，比较候选动作与历史基准动作的改善上下界。当候选在合理不确定性范围内均表现更优时进入推荐；对不同合理情形改善有好有坏时进入谨慎复核；缺乏稳定改善证据时拒绝推荐。

本部分最终回答的是：一个在代理模型上表现更好的候选，经过模型不确定性和决策目标不确定性的共同检验后，是否仍具有足够证据值得推荐。

## 第4 章 研究方案与技术路线

本研究按照“数据定义—代理学习—候选生成—预测校准—推荐资格判断”的顺序展开。各阶段解决的问题不同：Stage 0 明确状态、动作和质量响应及数据使用边界；Stage I 解决真实质量标签不足下的代理模型学习问题；Stage II 检验代理模型进入优化后是否产生历史支持不足的候选，并构造局部候选；Stage III 量化候选质量预测的不确定性；Stage IV 进一步考虑决策目标权重的不确定性，判断候选相对历史动作是否具备推荐条件。

各阶段均采用基于生产分组的数据隔离方式。外层测试分组只用于最终评价，不参与 Teacher 训练、伪标签生成、模型选择、不确定性校准和逆优化参数学习，以减少时间相邻样本和同一生产运行信息造成的数据泄漏。

### 4.1 Stage 0：数据审计与任务定义

本阶段的目的是对 MSD 连续制药数据进行统一整理，固定后续各阶段使用的变量、时间关系和数据边界。

设决策时刻 𝑡可获得的喂料、混合和压片过程历史为状态 $S_t$，可调操作参数为动作 $A_t$，下游片剂硬度为质量响应 $Y_{t+1}$。历史生产数据可表示为：

$$
(S_t,A_t,Y_{t+1})
$$

历史动作 $A_t$来源于既有生产过程，因此观测到的状态—动作组合主要集中在实际执行过的生产轨迹附近。后续候选动作虽然可能位于单个动作变量的历史取值范围内，但其与当前状态组成的 (𝑆, 𝑎)组合并不一定得到充分历史观测支持。

由于硬度等质量属性仅在部分时间点进行离线采样检测，真实质量标签数量较少，而不存在质量标签的过程窗口数量远大于有标签样本，因此进一步将数据区分为有标签集合 $D_L$和未标注过程集合 $D_U$。

数据划分以生产时间段或运行分组为基本单位，不随机拆分时间相邻窗口。每个外层验证中，训练分组用于模型拟合、伪标签生成和候选动作支持库构造；外层测试分组只用于最终评价。

本阶段输出：统一定义后的状态 𝑆、动作 𝐴、质量响应 𝑌，有标签集合 $D_L$、未标注集合 $D_U$，以及后续各阶段共同使用的生产分组划分。

### 4.2 Stage I：教师辅助Bootstrap 监督增强

Stage I 解决的是“真实质量标签较少时，如何获得可用于后续优化的质量代理模型”。

首先，在每个外层训练折内，先在有真实硬度标签的数据上训练HistGradientBoosting 和Random Forest 两个Teacher 模型。为降低单一Teacher 对有限标签样本的依赖，通过按生产分组进行30 次Bootstrap 重采样，形成多个Teacher 模型。各Teacher 对未标注过程窗口进行预测，设多个 Teacher 对样本 𝑥的预测为：

$$
\hat y^{(1)}(x),\ldots,\hat y^{(60)}(x),
$$

其预测均值作为伪标签：

$$
\tilde y(x)=\frac{1}{60}\sum_{b=1}^{60}\hat y^{(b)}(x)
$$

同时利用不同模型之间的分歧和Bootstrap 预测波动用于衡量伪标签的不确定性[7-9]。

对于预测分歧或波动较大的伪标签进行降低训练权重，Student 同时利用真实标签和伪标签进行训练，目标函数可以概括为：

$$
L=L_{\mathrm{real}}+\lambda_B L_{\mathrm{pseudo}}
$$

其中 $L_{\mathrm{real}}$为真实标签损失，$L_{\mathrm{pseudo}}$  为经过权重调整的伪标签损失，$\lambda_B$控制伪监督对训练的影响。

实验包括两类比较。第一类比较“仅真实标签”和“真实标签+伪标签”，判断监督增强是否改善分组外预测；第二类在相同监督条件下比较Physical-MultistageNet、Random-group、Single-stream 和 Flat MLP，判断真实生产阶段结构是否具有额外预测价值。

本阶段的伪标签仅来自历史已经发生的生产窗口，因此其作用是增加历史轨迹附近的监督密度，不能产生替代动作下的真实质量结果。

本阶段输出：质量代理模型$\hat f(S,a)$，以及代理模型在不同生产分组上的预测性能和模型间分歧信息。

### 4.3 Stage II：局部候选优化与离轨诊断

Stage II 解决的是“代理模型进入优化后，是否会产生历史支持不足的候选动作”。在得到质量代理模型 $\hat f(S,a)$后，进一步利用模型搜索候选操作参数。对于当前生产状态 𝑆和历史动作 $a_0$，首先利用代理模型预测不同候选动作对应的质量。设目标硬度为 $y^*$，候选动作 𝑎的名义质量偏差定义为：

$$
Q(S,a)=\lvert\hat f(S,a)-y^*\rvert.
$$

同时考虑候选动作相对当前历史动作 $a_0$的调整幅度：

$$
M(a,a_0)=\lVert a-a_0\rVert.
$$

名义候选动作由以下目标得到：

$$
a_N=\arg\min_{a\in A_{\mathrm{loc}}(S)}\{Q(S,a)+\lambda_M M(a,a_0)\}.
$$

其中 $A_{\mathrm{loc}}(S)$不是整个动作变量的全局范围，而是根据当前状态的相似历史状态构造局部动作集合，从而减少明显脱离历史经验的搜索。

但候选在代理模型上表现更好，并不意味着它具有充分历史支持。因此进一步定义状态—动作支持距离：

$$
d_T(S,a)=\min_{(S_i,A_i)\in D_{\mathrm{train}}}d((S,a),(S_i,A_i)).
$$

随后比较历史动作 $a_0$与优化候选 $a_N$的：

- 预测质量偏差；

- 动作变化幅度；

- 历史支持距离。

如果优化候选在代理模型上的预测质量更接近目标，但其状态—动作组合与历史训练数据的距离更大，则说明优化虽然带来了预测层面的改善，却同时降低了候选所获得的历史数据支持。

此外，在训练阶段隔离出的有标签验证样本上进一步分析支持距离与实际预测残差：

$$
\lvert Y_i-\hat f(S_i,A_i)\rvert
$$

如果较大的支持距离通常对应较大的预测误差，则说明历史支持程度可以作为候选风险的重要信号。

本阶段输出：局部候选动作 $a_N$、动作变化幅度 $M(a_N,a_0)$和历史支持距离 $d_T(S,a_N)$。

Stage II 可以识别候选是否偏离历史支持，但支持距离本身只能反映候选与历史数据的相似程度，不能直接给出质量预测可能偏离真实结果的幅度。因此，下一阶段进一步将历史支持、模型分歧等信息转化为候选相关的预测不确定性。

### 4.4 Stage III：候选质量预测的不确定性校准

Stage III 解决的是“对于 Stage II 得到的候选，其质量预测到底有多可信”。

由于不同候选动作得到的历史支持程度不同，本文不对所有候选使用同一个固定误差半径，而是构造随状态—动作变化的不确定性尺度：

$$
\hat\sigma(S,a)=\omega_1D_{\mathrm{ens}}(S,a)+\omega_2d_T(S,a)+\omega_3d_{\mathrm{group}}(S)
$$

其中 $D_{\mathrm{ens}}$表示代理模型间预测分歧，$d_T$  表示状态—动作历史支持距离，$d_{\mathrm{group}}$ 表示当前状态与训练生产工况之间的偏移。

随后，在与模型训练隔离、且具有真实硬度标签的校准数据上，计算标准化预测误差：

$$
R_i=\frac{\lvert Y_i-\hat f(S_i,A_i)\rvert}{\hat\sigma(S_i,A_i)+\varepsilon}.
$$

考虑连续生产数据中同一运行分组内部样本存在较强相关性，先在每个校准分组内汇总误差，再依据各分组得分的 $1-\alpha$  分位数确定校准系数$q_\alpha$，从而为每个候选构造预测区间：

$$
C_\alpha(S,a)=[\hat f(S,a)-q_\alpha\hat\sigma(S,a),\ \hat f(S,a)+q_\alpha\hat\sigma(S,a)].
$$

历史支持充分且模型预测一致的候选通常对应较窄的区间；支持减弱或模型分歧增大时，区间相应扩大。

候选排序因此由点预测转为比较区间端点相对目标硬度的最坏偏差。鉴于连续生产数据存在依赖和分布变化，本研究只在明确的数据划分与校准条件下解释共形覆盖，不将其外推为任意远离历史轨迹候选的无条件保证[16-17]。

本阶段输出：每个候选的质量预测区间及模型层面的不确定性信息。

上述结果能够回答候选质量预测是否具有足够把握，但尚不能直接判断是否值得改变当前操作。原因在于实际决策还需要权衡质量偏差、动作调整幅度和风险，而这些目标之间的相对权重并不能由质量预测模型确定。

### 4.5 Stage IV：目标参数不确定性下的推荐资格判断

Stage IV 解决的是“即使候选的质量改善在模型误差下仍成立，这个动作是否值得相对历史动作进行调整”。离线历史数据能够观察过去实际执行的操作，但无法直接知道操作人员或控制系统在不同质量、动作变化和风险之间的真实权衡。因此，本文将历史动作表示为一个多目标决策问题：

$$
J(a\mid S,\vartheta)=\vartheta_QQ(a,S)+\vartheta_MM(a,a_{\mathrm{prev}})+\vartheta_RR(a,S)
$$

其中 $\vartheta=(\vartheta_Q,\vartheta_M,\vartheta_R)$分别表示质量偏差、动作变化和风险对应的未知目标权重。

如果直接人为指定一组权重，则最终推荐可能依赖研究者的主观设定。为减少这一影响，本文利用历史实际动作作为决策行为信息，通过逆优化寻找能够解释历史操作的目标参数。

对于历史状态 $S_i$ 和实际观测动作 $A_i^{\mathrm{obs}}$，定义：

$$
g_i(\vartheta)=J(A_i^{\mathrm{obs}}\mid S_i,\vartheta)-\min_{a\in A_{\mathrm{loc}}(S_i)}J(a\mid S_i,\vartheta).
$$

较小的$g_i(\vartheta)$表示该组目标权重与历史操作更相容。

传统逆优化通常给出参数点估计，但在历史动作变化有限、决策存在噪声或模型存在偏差时，单一参数可能不稳定。数据驱动逆优化和Conformal Inverse Optimization 因此为从历史决策中学习参数集合提供了更合适的工具[19-22]。

本文据此利用历史决策拟合与校准形成目标参数集合 $\Theta_\alpha$，并将 Stage III 得到的模型预测不确定性共同纳入候选动作的压力测试。对稳健候选 𝑎与历史基准动作 $a_0$，分别计算在合理参数和模型误差范围内的最坏和最好改善：

$$
\begin{aligned}\Delta_{\mathrm{lower}}&=\min_{\vartheta,\xi}[J(a_0;\vartheta;\xi)-J(a;\vartheta;\xi)],\\\Delta_{\mathrm{upper}}&=\max_{\vartheta,\xi}[J(a_0;\vartheta;\xi)-J(a;\vartheta;\xi)].\end{aligned}
$$

最终形成三级推荐规则：若 $\Delta_{\mathrm{lower}}>0$，说明在当前考虑的合理情形下候选均优于历史动作，记为 Recommend；若 $\Delta_{\mathrm{lower}}\leq0<\Delta_{\mathrm{upper}}$，不同合理情形下结论不一致，记为 Caution；若 $\Delta_{\mathrm{upper}}\leq0$，即使较有利情形下也不能体现改善，则记为 Reject。

本阶段输出：Recommend、Caution 或 Reject。

Stage IV 不再重新寻找一个名义上更优的动作，而是判断前述候选在当前历史证据和不确定性范围内是否具备推荐条件。

### 4.6 实证设计与研究假设

为识别各阶段方法的增量作用，并减少时间相邻样本或同一生产运行信息在不同数据用途之间的泄漏，本文采用基于生产分组的外层交叉验证。外层训练分组用于Teacher 拟合、伪标签生成、Student 训练、局部候选集合构造以及不确定性和逆优化模型的拟合与校准；外层测试分组只用于最终评价，不参与参数估计或阈值确定。

#### 4.6.1 增量对比方案

设置A0—A5 逐层增量方案，使每次比较只增加一个主要机制，从而分别考察监督增强、工艺结构、局部优化、不确定性校准和推荐资格判断的作用。

| 方案 | 方法设置 | 主要比较目的 |
|---|---|---|
| A0 | 仅使用真实质量标签训练 Student | 作为预测基线 |
| A1 | A0 + Teacher-assisted Bootstrap 伪监督 | 检验监督增强的增量作用 |
| A2 | A1 + Physical / Random-group / Single-stream / Flat 结构消融 | 检验多阶段结构的增量价值 |
| A3 | A2 + 局部候选优化 | 检验代理模型用于候选决策后的改善与离轨风险 |
| A4 | A3 + 候选质量预测的不确定性校准 | 检验预测不确定性处理的作用 |
| A5 | A4 + 目标参数不确定性下的推荐资格判断 | 检验模型与决策参数不确定性下的最终推荐可靠性 |

#### 4.6.2 研究假设

围绕上述比较方案，提出以下可检验假设：

**H1：监督增强有效性假设。**

在模型结构和外层数据划分保持一致的条件下，加入经过筛选的Teacher-assisted Bootstrap 伪监督后，Student 在真实质量标签测试集上的预测误差降低。

**H2：工艺阶段结构增量假设。**

在训练数据、伪标签、训练预算和评价协议一致的条件下，依据真实Feeder—Blender—Tablet Press 工艺顺序构建的结构模型，在质量预测和生产分组外泛化方面优于随机阶段分组、单流时序或扁平结构等对照模型。

**H3：优化离轨风险假设。**

在局部候选优化过程中，代理模型产生的名义优化候选相较于历史实际动作，可能具有更低的预测质量偏差，但同时具有更大的状态—动作历史支持距离；且历史支持距离较大的样本通常对应更大的预测残差。

**H4：不确定性校准有效性假设。**

候选相关的不确定性尺度与实际预测误差具有正向对应关系；随着历史支持减弱或模型分歧增加，预测区间相应扩大，并在覆盖率与区间宽度之间形成可观察的权衡。

**H5：选择性推荐假设。**

加入CIO 启发的资格判断后，提高推荐标准会降低自动推荐比例，同时降低被保留候选的条件风险，形成推荐覆盖率与条件风险之间的选择性权衡。

#### 4.6.3 评价指标

评价指标分为预测、不确定性和决策三个层面。预测层报告MAE、R²、生产分组等权结果及不同随机种子下的稳定性；不确定性层报告平均覆盖率、最差生产分组覆盖率、预测区间宽度以及不确定性尺度与真实误差之间的关系；决策层报告名义改善、稳健改善上下界、动作移动幅度、历史支持距离以及Recommend、Caution 和Reject 的比例。

## 第5 章 预期目标与拟形成的成果

### 5.1 预期研究目标

预期研究目标包括四个方面：建立明确的数据处理和验证规则，固定状态、动作、质量标签及时间对应关系；完成监督增强与工艺阶段结构的分离比较，识别两者对分组外预测的增量作用；在历史支持约束下生成局部候选，并记录候选来源、动作变化和支持距离；形成包含预测校准和推荐资格判断的完整流程，明确其适用条件和拒绝规则。

### 5.2 拟体现的贡献与成果形式

本研究拟形成的主要贡献集中在三个方面：区分标签稀疏与优化离轨两类问题；在统一的分组外验证协议下比较监督增强和工艺阶段结构的增量作用；将候选相关的不确定性进一步用于推荐资格判断，使模型在证据不足时能够保留复核或拒绝推荐。

预期成果包括硕士学位论文、可复现的实验代码与配置、数据和变量处理说明，以及覆盖预测性能、不确定性校准和候选资格判断的实验结果。

## 第6 章 已完成工作与进度安排

### 6.1 已完成的研究基础

目前已完成连续制药数据整理、质量预测任务定义以及Stage I 教师辅助监督增强的初步实验。

数据方面，已完成MSD 连续片剂制造数据的读取、时间戳校正、过程变量整理和跨阶段对齐，并围绕Feeder、Blender 和Tablet Press 三个生产阶段构造过程历史输入。研究以片剂硬度为主要质量响应，将可操纵过程参数和历史过程状态作为预测输入，并按生产分组划分外层训练集和测试集，以减少时间相邻样本带来的信息泄漏。

模型方面，已建立HistGradientBoosting 和Random Forest 等表格模型基线，并完成多阶段结构代理的初步训练。针对真实硬度标签较少的问题，在每个外层训练折内按生产分组进行Bootstrap 重采样，分别训练HistGradientBoosting 和Random Forest Teacher 形成ensemble，再对无真实质量标签的历史过程窗口生成伪标签，并依据Teacher 分歧和Bootstrap 预测波动降低高不确定性伪标签的权重。测试分组不参与伪标签生成。

在相同数据划分和伪监督条件下，已完成Physical-MultistageNet、Random-group、Single-stream 和Flat MLP 四类Student 的初步对比。结果见下表。

| Student | MAE：仅真实标签 | MAE：加入伪标签 | R²：仅真实标签 | R²：加入伪标签 |
|---|---:|---:|---:|---:|
| Physical-MultistageNet | 0.7472 | 0.6347 | −0.1489 | 0.1783 |
| Random-group | 0.7497 | 0.6676 | −0.1545 | 0.0952 |
| Single-stream | 0.7504 | 0.6949 | −0.2268 | 0.0057 |
| Flat MLP | 0.8445 | 0.6863 | −0.5357 | 0.0348 |

初步结果显示，四类Student 加入伪监督后MAE 均下降。Physical-MultistageNet 的MAE 由0.7472 降至0.6347，下降约15.1%，R²由−0.1489提高到0.1783；在加入相同伪监督后，其MAE 也低于Random-group、Single-stream 和Flat MLP。现有结果为监督增强和真实工艺阶段结构的潜在增量作用提供了初步证据。目前已完成从原始数据处理到稀疏监督质量代理学习的第一阶段验证。后续工作将以该代理模型为基础，进一步研究局部候选优化、离轨风险、不确定性校准和推荐资格判断。

### 6.2 后续进度安排

2026 年9 月至2027 年2 月：完善Stage I 的结构比较和稳健性验证；基于相似历史状态构造局部候选动作集合，比较历史动作与优化候选的质量偏差、动作变化和支持距离；完成候选相关不确定性尺度与分组级共形校准；进一步学习与历史动作相容的目标参数集合，计算候选相对基准动作的改善上下界，形成推荐、谨慎复核和拒绝三类资格规则，并完成A0—A5 的主要增量实验。

2027 年3 月至5 月：完成敏感性分析和稳健性检验，整理代码、图表和复现实验记录，完成学位论文撰写、修改和答辩准备。

## 参考文献

[1] MARTAGAN T, BAAIJENS M, DIRCKX C, et al. MSD: Continuous Pharmaceutical Manufacturing Data for the 2024 MSOM Data-Driven Research Challenge[J]. Manufacturing & Service Operations Management,2024, 26(5): 1587-1604. DOI:10.1287/msom.2024.0860.

[2] HOLMAN J, TANTUCCIO A, PALMER J, et al. A very boring 120 h: 15 million tablets under a continuous state of control[J]. Powder Technology,2021, 382: 208-231. DOI:10.1016/j.powtec.2020.12.073.

[3] BHALODE P, TIAN H, GUPTA S, et al. Using residence time distribution in pharmaceutical solid dose manufacturing—A critical review[J].International Journal of Pharmaceutics, 2021, 610: 121248.DOI:10.1016/j.ijpharm.2021.121248.

[4] SHAO X, CHOUDHARY V, DING J. Interrupted Continuity: An Empirical Analysis of Interruptions in Continuous Pharma Manufacturing[R/OL].Nanyang Business School Research Paper No. 25-05, 2025[2026-08-30].DOI:10.2139/ssrn.5160335.

[5] CHO H, KIM K, YOON K, et al. MMP Net: A feedforward neural network model with sequential inputs for representing continuous multistage manufacturing processes without intermediate outputs[J]. IISE Transactions, 2024, 56(10): 1058-1069.DOI:10.1080/24725854.2023.2242434.

[6] CHO H, LIM C. Multistage Net: Learning Continuous Multistage Manufacturing Processes of Liquid Products Without Intermediate Output and Lead-Time Labels[J]. IEEE Transactions on Industrial Informatics,2024, 20(12): 13765-13775. DOI:10.1109/TII.2024.3432134.

[7] ZHANG Y L, ZHOU J, SHI Q, et al. Exploring the combination of self and mutual teaching for tabular-data-related semi-supervised regression[J].Expert Systems with Applications, 2023, 213: 118931.DOI:10.1016/j.eswa.2022.118931.

[8] JO Y, KAHNG H, KIM S B. Deep semi-supervised regression via pseudo-label filtering and calibration[J]. Applied Soft Computing, 2024, 161:111670. DOI:10.1016/j.asoc.2024.111670.

[9] KIM S, KIM J. Meta pseudo label tabular-related regression model for surrogate modeling[J]. Expert Systems with Applications, 2025, 261:125520. DOI:10.1016/j.eswa.2024.125520.

[10] DESTRO F, INGUVA P K, SRISUMA P, et al. Advanced methodologies for model-based optimization and control of pharmaceutical processes[J].Current Opinion in Chemical Engineering, 2024, 45: 101035.DOI:10.1016/j.coche.2024.101035.

[11] DAN A, RAMACHANDRAN R. Autoencoder-based inverse design and surrogate-based optimization of an integrated wet granulation manufacturing process[J]. International Journal of Pharmaceutics: X, 2024,8: 100287. DOI:10.1016/j.ijpx.2024.100287.

[12] TSOCHATZIDI A, CENCI F, ARONIADA M, et al. A novel surrogate-based optimisation framework for pharmaceutical process systems[J].International Journal of Pharmaceutics, 2025, 682: 125861.DOI:10.1016/j.ijpharm.2025.125861.

[13] VEGA-ZAMBRANO C, DIANGELAKIS N A, CHARITOPOULOS V M.Data-driven model predictive control for continuous pharmaceutical manufacturing[J]. International Journal of Pharmaceutics, 2025, 672:125322. DOI:10.1016/j.ijpharm.2025.125322.

[14] WANG T, TASKIRAN N P, IYENGAR G. Optimizing Pharmaceutical Control with Multi-Task Contextual Bandits: Addressing Batch Heterogeneity for Improved Manufacturing Efficiency[R/OL]. SSRN Working Paper, 2025[2026-08-30]. https://ssrn.com/abstract=5341529.

[15] PRUDENCIO R F, MAXIMO M R O A, COLOMBINI E L. A Survey on Offline Reinforcement Learning: Taxonomy, Review, and Open Problems[J]. IEEE Transactions on Neural Networks and Learning Systems, 2024, 35(8): 10237-10257. DOI:10.1109/TNNLS.2023.3250269.

[16] OLIVEIRA R I, ORENSTEIN P, RAMOS T, et al. Split Conformal Prediction and Non-Exchangeable Data[J]. Journal of Machine Learning Research, 2024, 25(225): 1-38.

[17] GIBBS I, CANDÈS E J. Conformal Inference for Online Prediction with Arbitrary Distribution Shifts[J]. Journal of Machine Learning Research,2024, 25(162): 1-36.

[18] HULLMAN J, WU Y, XIE D, et al. Conformal Prediction and Human Decision Making[EB/OL]. arXiv:2503.11709, 2025[2026-08-30].https://arxiv.org/abs/2503.11709.

[19] CHAN T C Y, MAHMOOD R, ZHU I Y. Inverse Optimization: Theory and Applications[EB/OL]. arXiv:2109.03920, 2022[2026-08-30].https://arxiv.org/abs/2109.03920.

[20] ZATTONI SCROCCARO P, ATASOY B, MOHAJERIN ESFAHANI P.Learning in Inverse Optimization: Incenter Cost, Augmented Suboptimality Loss, and Algorithms[J]. Operations Research, 2024, 73(5): 2661-2679.DOI:10.1287/opre.2023.0254.

[21] ASWANI A, SHEN Z J, SIDDIQ A. Inverse Optimization with Noisy Data[J]. Operations Research, 2018, 66(3): 870-892.DOI:10.1287/opre.2017.1705.

[22] LIN B, DELAGE E, CHAN T C Y. Conformal Inverse Optimization[C]//Advances in Neural Information Processing Systems 37.2024: 63534-63564.

[23] DIMANIDIS I, OK T, MOHAJERIN ESFAHANI P. Offline Reinforcement Learning via Inverse Optimization[J]. Transactions on Machine Learning Research, 2026.

[24] INTERNATIONAL COUNCIL FOR HARMONISATION. ICH Harmonised Guideline Q13: Continuous Manufacturing of Drug Substances and Drug Products[S]. Final version, 2022.

[25] 国家药品监督管理局药品审评中心. 化药口服固体制剂连续制造技术指导原则（试行）[S]. 2023.
