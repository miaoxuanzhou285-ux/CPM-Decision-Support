# 原工作区与仓库目录映射

原路径相对于原科研工作区根目录。两套实验工程在 B 批沿用原名和同级关系，先按清单选择文件。原有运行读取和输出路径保持可追溯。

| 原工作区路径 | 仓库位置 | 收录状态 |
|---|---|---|
| AGENTS.md | AGENTS.md | A 批阅读版 |
| 00_项目说明/ 四份管理文档 | docs/ | A 批阅读版，外部材料通过证据索引查找 |
| 00_项目说明/ 开题、Roadmap、分阶段报告 | docs-background/ 和 docs/EVIDENCE_INDEX.md | A 批索引，报告候选待审，原 PDF 留受控存档 |
| MultistageNet-main 2/ 和 MultistageNet-Stage1-TeacherBootstrap-share-20260827/ | 仓库根下同名并列，src/、scripts/、tests/ 提供导航 | A 批索引，B 批候选代码按原路保留 |
| 两工程 save/analysis/ 的协议 | configs/ 与原运行路径 | A 批索引，B 批待审阅冻结配置；运行依原路径恢复冻结字节 |
| 两工程 Dataset、dataset_v4/v5/v5_60s、MSOM 原始数据及划分 | data/ | A 批数据说明；经授权数据在独立副本恢复 |
| 两工程 save/、Stage I results/、04_实验结果与图表/ 和 report_assets/ | results/ | A 批索引，C 批候选证据，逐行材料在受控存档 |
| 05_脚本工具/、根级构建脚本、02_代码工程/ | scripts/、src/ | A 批使用实验工程的入口索引，其余按需要另审 |
| 01_汇报论文成品/、08_毕业论文/、论文骨架 | thesis/ | A 批写作入口，草稿和学校材料留本地 |
| 90_旧版本归档/、旧报告及版本记录 | archive/ | A 批索引，保留历史、失败记录与原协议 |
| 06_文献资料/、07_培养流程附件/、临时目录 | docs-background/ 或本地 | 可核实出处入索引；第三方全文、个人材料、缓存本地保留 |

[证据索引](EVIDENCE_INDEX.md) · [环境与复现](REPRODUCIBILITY.md)

## 背景资料与导师会议

| 原科研工作区位置 | 共享位置 | 范围 |
|---|---|---|
| 00_项目说明/ 的开题终版与 Roadmap 0815 | [背景材料索引](../docs-background/README.md) · [研究基线](../docs-background/RESEARCH_BASELINE.md) | 阅读版和哈希，含个人信息或待授权原件继续受控。 |
| 07_培养流程附件/开题材料/ | [开题评审意见](../docs-background/Proposal_Review_Feedback.md) | 作者提供的原句和已核出处，签署表件留原档。 |
| 06_文献资料/、01_汇报论文成品/、原开题参考文献 | [文献知识库](../docs-background/literature/README.md) | 题录、阅读状态、单一主要归类及原文路径；全文按原权限访问。 |
| 00_项目说明/meetings/ | [导师会议](meetings/README.md) | 已审反馈与研究者整理。 |
| 00_项目说明/research-background/ | docs-background/ | 本地索引及共享阅读版从原工作区同步。 |

## D 批运行目录

受控包以 SHA-256 对象去重，再恢复两套原名工程、同级原始数据及各工程内冻结协议与产物。布局和跨工程调用见 [运行指南](EXPERIMENT_RUN_GUIDE.md)。
