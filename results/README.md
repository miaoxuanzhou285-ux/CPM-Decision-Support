# 实验产物与证据

文件名对应原工程中 `save/analysis/` 或项目报告，原路径和入库状态见 [证据索引](../docs/EVIDENCE_INDEX.md)，候选大小和 SHA-256 见本地审阅清单。复现材料按 [数据职责](../data/README.md) 和 [协议](../configs/README.md) 取用。

| 实验 | 优先保留的证据 |
|---|---|
| Stage I v0.2 | `stage1_entered_floor_v02/` 的协议、运行完成标记、指标、配对差、预测、分组与日志。保留失效区间和双方主要比较。 |
| X07–X11 | 各独立目录及 `stage1_final_evidence_audit_20261206/`。涵盖旧实现预检、检查点回放、不同预算和四类快照、复用校验、失败日志。 |
| D12 | `stage23_d12_r2_full/` 的 `complete.json`、`independent_replay.csv`、H3/H4 汇总及逐区间表。保留原冒烟和校准失败、修复记录。 |
| D13/D14 | `stage12_physical_bridge_v1`、`stage12_physical_bridge_v1_verification`、`physical_stage3_d13_v1`、`press_eligibility_ablation_20261204`。包括共同候选、训练或复用清册、独立校准、Hold/Abstain 及失败状态。 |
| D15 | `stage3_u23_d15_20261204/run_v2/` 的独立核验、覆盖、宽度、超宽、阈值和策略证据，保留首跑失败日志及工程修复。 |
| Stage IV | `dataset_v5_60s_stage3_inverse_rationalization_formal_summary.csv`、`dataset_v5_60s_fill_change_event_io_formal_summary.csv`、`stage4_history_audit_20261204/`。保留 `NO_GO_STOP_AFTER_STAGE3A` 和 `NO_GO_EVENT_STAGE3B` 及触发门槛。 |

建议候选结果优先取去标识汇总与可发布图表。逐样本、候选级、可能可联结的逐区间表、原始日志和模型文件继续由受控存档负责。每个外部产物以实验 ID、冻结版本、相对路径、大小和哈希核验。


[仓库内汇总结果、完成与核验字段](evidence/README.md) · [论文汇总图](figures/README.md)
