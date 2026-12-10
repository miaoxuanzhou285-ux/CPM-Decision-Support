# 数据来源与处理

项目使用 2024 MSOM Data-Driven Research Challenge 的 MSD 连续压片数据。原始文件通过主办方入口按其条件获取。论文 DOI 和挑战入口分别提供数据描述与获取说明。[Martagan 等（2024）](https://doi.org/10.1287/msom.2024.0860) · [MSOM 挑战说明](https://pubsonline.informs.org/page/msom/data-driven-challenge)

原工作区有 `MultistageNet-main 2/MSOM data external sharing/`，但 Stage 0 的 `build_dataset_v5.py` 计算的是主工程**同级**的 `MSOM data external sharing/`，并读工程内 `dataset_v4/`。在独立回放目录安排授权副本或等效映射，先核对输入存在及哈希。`build_dataset_v5.py` 生成 30 秒 DatasetV5，`build_dataset_v5_60s.py` 复用构建逻辑生成 60 秒派生表。机器分钟、硬度锚点和特征说明的冻结路径见 [配置索引](../configs/README.md)。

Stage I 使用录入时间向下取整的 60 s 队列。硬度单位为 kp，每次为 10 片平均。393 条有效测量覆盖 67 个 API 补料间生产区间，每条有效测量恰有一次外测。D12 保留五外折，每折另留 14 个 Calibration 区间。严格预动作时点基于闭桶可用假定，真实控制命令、生效与发布时点仍待核实。

候选划分文件为 Stage I v0.2 的 `fold_assignment.csv`、`cohort_audit.csv` 及 EXP-03P r2 的 `fold_roles.csv`。其原表可能含生产区间、可联结标识、时间、工艺状态或质量字段，随结果受控保存。获准后可发布经过审查的列级副本，保留原冻结文件的哈希、生成逻辑及字段映射。批次或测量行级清单不作为本次初始化包的一部分。

数据论文的可引用性与数据文件的再分发权限分别核对。A 批只收录文字说明。派生数据、样本级和批次级产物须按授权范围恢复到独立运行副本，明细见 [证据索引](../docs/EVIDENCE_INDEX.md)。

## D 批已准备的数据

本地受控包包含原始机器和上下文工作簿、V4 必要前置及 V5 30 s/60 s。Stage I 及主工程的 V5 60 s 以两套实际读取路径恢复。v0.2 队列与折分、EXP-03P r2 划分及逐折 Teacher 产物同包恢复。原文中的公开仓库纳入规则继续适用。 [恢复命令](../docs/EXPERIMENT_RUN_GUIDE.md)
