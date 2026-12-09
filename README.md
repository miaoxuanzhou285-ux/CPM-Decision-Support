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

| 路径 | A 批内容 |
|---|---|
| docs/、docs-background/ | 管理文档、证据与背景索引 |
| src/、scripts/、tests/ | 代码、运行脚本及验收的原路径索引 |
| configs/、data/、results/ | 冻结协议、数据来源及关键结果索引 |
| thesis/、archive/ | 写作和历史材料入口 |

## 复现

可审阅研究进度、核心报告、环境声明和证据来源。B 批纳入了经审查的课题脚本和冻结配置，部分上游依赖留在受控存档。真实数据训练与回放需要授权 MSD 数据、对应派生表、折内角色和独立存档。[数据来源与恢复](data/README.md) · [环境与复现](docs/REPRODUCIBILITY.md)

仓库组织参考 [Meeting-Game](https://github.com/Muilrz/Meeting-Game)。

[代码来源与纳入记录](docs/B_PROVENANCE.md) · [增量同步](docs/SYNC.md)
