# CPM-Decision-Support

硕士论文《面向连续制药的稀疏监督学习与可靠决策支持》。

Sparse-supervision learning and reliable decision support for continuous pharmaceutical manufacturing.

连续压片产生密集的工艺记录，硬度来自离散抽样。项目研究稀疏标签下的生产分组外质量预测，以及严格预动作条件下的局部候选排序、离轨风险、预测校准和推荐资格。

## 技术路线与进度

| 阶段 | 研究问题与证据 |
|---|---|
| Stage 0 · EXP-00 | 冻结 60 秒 DatasetV5 时间锚点和窗口，得到 393 条硬度测量与 67 个生产区间。录入时刻的物理对应仍待核实。 |
| Stage I · H1/H2 | 对照 Bootstrap 伪监督和工艺结构。正式 v0.2 缺少稳定优势证据。X07–X11 属同源探索，固定 704 次更新的方案 B 待导师确认。 |
| Stage II · H3 | 用严格预动作状态与 Fill 代理评估局部候选和离轨风险。D12–D14 已核验，H3 部分支持，真实动作时点与可行域待核实。 |
| Stage III · H4 | 用分组共形校准评估观察动作的覆盖、宽度及 U0–U3 尺度。D15 已核验，H4 部分支持，保留漏覆盖和超宽结果。 |
| Stage IV · H5 | 研究选择性推荐的推荐率与条件风险。保留两项历史 NO_GO，完整 CIO 和 H5 缺少独立决策与风险真值。 |

## 从哪里开始读

- [项目状态](docs/PROJECT_STATUS.md) · [研究决策](docs/RESEARCH_DECISIONS.md) · [实验计划](docs/EXPERIMENT_PLAN.md) · [论文状态](docs/THESIS_STATUS.md)
- [核心研究报告](docs/reports/README.md) · [实验汇总与核验](results/evidence/README.md) · [论文汇总图](results/figures/README.md)
- [背景材料](docs-background/README.md) · [证据索引](docs/EVIDENCE_INDEX.md) · [目录映射](docs/DIRECTORY_MAP.md) · [协作规则](AGENTS.md)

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

完整实验复现需要恢复相应授权数据、冻结配置及相关依赖。目前尚未完成独立环境下的端到端复现验收。

## 项目维护

- [科研协作规范](AGENTS.md)
- [代码来源与许可说明](docs/UPSTREAM.md)
- [代码来源与纳入记录](docs/B_PROVENANCE.md)
- [科研证据索引](docs/EVIDENCE_INDEX.md)
- [增量同步与版本维护](docs/SYNC.md)
