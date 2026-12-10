# CPM-Decision-Support

硕士论文《面向连续制药的稀疏监督学习与可靠决策支持》。

Sparse-supervision learning and reliable decision support for continuous pharmaceutical manufacturing.

连续压片产生密集的工艺记录，硬度来自离散抽样。项目研究稀疏标签下的生产分组外质量预测，以及严格预动作条件下的局部候选排序、离轨风险、预测校准和推荐资格。

## 研究技术路线

研究路线与 H1–H5 以开题终版 §4.6 为准。导师 Research Roadmap 补充方法设计。详见 [研究背景索引](docs-background/README.md)。

本研究基于 MSD 连续片剂生产的离线观测数据，关注两个核心问题：一是稀疏质量监督下的代理模型学习，二是代理模型进入优化后产生的离轨风险与决策可靠性问题。

研究按照“数据定义—代理学习—候选生成—预测校准—推荐资格判断”的顺序展开。

| 阶段 | 研究目标 | 核心方法 | 阶段输出 |
|---|---|---|---|
| Stage 0：数据审计与任务定义 | 明确生产状态、操作动作、质量响应及信息边界 | 数据清洗、时间对齐、工艺窗口构建、生产分组隔离 | 统一数据集与实验协议 |
| Stage I：稀疏监督与结构代理学习 | 缓解真实质量标签不足，检验工艺阶段结构的预测价值 | Teacher-assisted Bootstrap、伪标签筛选与降权、Physical-MultistageNet 及结构对照 | 质量代理模型及预测性能证据 |
| Stage II：代理优化与离轨风险诊断 | 研究代理模型进入优化后，名义质量改善与历史支持之间的关系 | 严格预动作代理、局部候选构造、代理模型优化、联合状态—动作支持距离 | 名义优化候选、动作变化及历史支持信息 |
| Stage III：预测不确定性与共形校准 | 量化候选质量预测的不确定性，研究名义最优性与稳健性之间的权衡 | 模型分歧、历史支持与工况偏移尺度、分组共形校准、最坏质量偏差评价 | 候选预测区间及稳健候选 |
| Stage IV：目标参数不确定性与推荐资格 | 判断候选在模型误差与目标权重不确定性下是否值得推荐 | 逆优化、Conformal Inverse Optimization（CIO）启发的参数集合与候选压力测试 | 改善上下界及 Recommend / Caution / Reject 资格判断 |

各阶段采用生产分组隔离的实验设计，区分历史观察动作下的真实预测误差、未实施候选动作下的模型条件结果以及需要独立证据支持的实际决策风险。

本研究定位为离线可靠决策支持，不将模型预测的质量改善直接解释为真实生产改善或闭环控制效果。

## 当前研究进度

| 阶段 | 对应研究假设 | 当前证据与待解决问题 |
|---|---|---|
| Stage 0 | 数据与任务基础 | 已完成 DatasetV5 数据构建及分组核验，包含393条硬度测量与67个生产区间；物理时间对应及决策信息时点仍待核实 |
| Stage I | H1：监督增强有效性；H2：工艺阶段结构增量 | 已完成主实验、结构对照和机制分析。原正式协议缺少稳定优势证据，长预算同源探索提供条件性证据；结构模型的物理可解释性需进一步阐明 |
| Stage II | H3：优化离轨风险 | 已完成严格预动作代理、局部候选优化及离轨诊断，H3部分支持；决策评价基准及预测误差向决策误差的传递仍需进一步研究 |
| Stage III | H4：不确定性校准有效性 | 已完成分组共形校准与不确定性尺度比较，H4部分支持；稳健决策表现及名义最优性损失的权衡仍需进一步评价 |
| Stage IV | H5：选择性推荐 | 已完成历史动作逆优化资格检验，保留两项NO_GO结论；完整CIO及实际条件风险的验证仍存在识别与数据限制 |

详细实验协议、研究结果及证据见 [项目状态](docs/PROJECT_STATUS.md) 和 [核心研究报告](docs/reports/README.md)。

## 研究依据

- [开题终版脱敏阅读版](docs-background/Thesis_Proposal_Final.md) · [开题与 Roadmap 原件索引](docs-background/README.md) · [参考文献知识库](docs-background/literature/README.md) · [PDF 授权清单](docs-background/literature/PDF_INVENTORY.md)
- [研究基线与 H1–H5](docs-background/RESEARCH_BASELINE.md) · [开题评审意见及响应](docs-background/Proposal_Review_Feedback.md) · [导师会议反馈](docs/meetings/README.md)

## 从哪里开始读

- [项目状态](docs/PROJECT_STATUS.md) · [研究决策](docs/RESEARCH_DECISIONS.md) · [实验计划](docs/EXPERIMENT_PLAN.md) · [论文状态](docs/THESIS_STATUS.md)
- [核心研究报告](docs/reports/README.md) · [实验汇总与核验](results/evidence/README.md) · [论文汇总图](results/figures/README.md)
- [背景材料](docs-background/README.md) · [证据索引](docs/EVIDENCE_INDEX.md) · [目录映射](docs/DIRECTORY_MAP.md) · [协作规则](AGENTS.md)
- [导师会议与研究反馈](docs/meetings/README.md) · [2026-12-08 导师进度汇报反馈](docs/meetings/2026-12-08-supervisor-meeting.md)


## 目录

| 路径 | 目录说明 |
|---|---|
| `docs/` | 研究状态、实验计划、研究决策、核心报告及证据索引 |
| `docs-background/` | 研究背景、开题报告、导师路线图及文献索引 |
| `MultistageNet-main 2/` | 数据处理、严格预动作代理、候选优化、共形校准及逆优化资格检验 |
| `MultistageNet-Stage1-TeacherBootstrap-share-20260827/` | Bootstrap 监督增强、工艺结构对照、机制分析及结构代理桥接 |
| `configs/` | 冻结实验协议、参数配置及配置恢复清单 |
| `data/` | 数据来源、授权说明及数据恢复指引 |
| `results/evidence/` | 核心实验汇总结果及核验记录 |
| `results/figures/` | 论文汇总图表 |
| `src/` | 核心代码索引 |
| `scripts/` | 实验运行入口及使用说明 |
| `tests/` | 模型正确性及实验验收说明 |
| `thesis/` | 论文写作材料索引 |
| `archive/` | 历史实验及受控存档索引 |

## 实验环境与复现说明

### 实验环境

- Operating System: Windows 11
- Python: 3.12.7
- Computing Device: CPU
- Main Libraries: PyTorch、scikit-learn、NumPy、pandas、SciPy、Matplotlib

具体依赖版本见 [requirements.txt](requirements.txt)。

### 实验复现

本仓库包含经审查的实验代码、冻结配置、核心研究报告、实验汇总结果及核验记录，支持研究方法审阅、实验协议追溯和结果分析。

实验入口及相关说明：

- [实验运行入口](scripts/README.md)
- [环境配置与复现指南](docs/REPRODUCIBILITY.md)
- [冻结实验配置](configs/README.md)
- [配置恢复清单](configs/RESTORE_MANIFEST.md)
- [数据来源与恢复说明](data/README.md)
- [实验结果与核验记录](results/evidence/README.md)

### 复现边界

受数据授权及第三方代码许可限制，部分上游模型依赖、MSD 原始数据、处理数据、逐样本实验产物及模型检查点未纳入本仓库。

D 批将这些运行材料整理成独立受控包，恢复后可使用原实验入口。运行验收按数据重建、冒烟、检查点回放、指标复算和全量重训逐项记录。 [实验运行指南](docs/EXPERIMENT_RUN_GUIDE.md) · [D 批验收记录](docs/D_RUNTIME_ACCEPTANCE.md)

## 项目维护

- [科研协作规范](AGENTS.md)
- [代码来源与许可说明](docs/UPSTREAM.md)
- [代码来源与纳入记录](docs/B_PROVENANCE.md)
- [科研证据索引](docs/EVIDENCE_INDEX.md)
- [增量同步与版本维护](docs/SYNC.md)
