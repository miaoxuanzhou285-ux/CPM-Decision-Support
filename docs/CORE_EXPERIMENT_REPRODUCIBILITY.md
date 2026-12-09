# 核心实验自主验证与复现清单

登记日期为 2026-12-09（北京时间）。依据 [导师会后回复](meetings/2026-12-08-supervisor-meeting.md)、[项目状态](PROJECT_STATUS.md)及[冻结协议记录](EXPERIMENT_PLAN.md)。本轮静态盘点使用既有核验记录。每项的作者状态均为**本人理解待说明、独立复现未登记、未验收**，由作者本人操作并留下证据后更新。P0 首先覆盖可能进入正文的证据链。X07、X10、X11 可随正文用途取舍，原始记录仍应留存。

## 共同运行与交付条件

- 以下路径相对于受控原科研工作区。**主工程**为 `MultistageNet-main 2/`，**Stage I 工程**为 `MultistageNet-Stage1-TeacherBootstrap-share-20260827/`。每节命令从指定工程根目录执行。共享仓库可用于阅读，完整运行依赖受控数据、冻结依赖及原工程的同级布局。带尖括号的值须先替换。命令来自入口或冻结资料的静态核对。
- 所列入口只能在独立复现副本中使用。先保护源目录、核对原始数据与配置哈希，隔离所有写入。没有输出选项的入口会写入工程固定位置。两套工程的相对路径要保留，恢复所需的旧产物应复制到对应位置。先做单折或少量重放，验收流程另行确认后再扩大。
- 现代实验已记录 Windows 11 CPU、Python 3.12.7、PyTorch 2.9.1+cpu、NumPy 2.2.6、pandas 2.3.3、SciPy 1.16.2、scikit-learn 1.8.0。实际依赖以各冻结协议和日志为准，补记线程、设备、版本、代码哈希。历史 Stage IV 的训练环境仍待逐项追溯。
- 每项交付至少包括原始及处理数据清单与哈希、数据生成入口、分组和数据角色、配置与种子、命令与日志、训练曲线与检查点、原始预测或候选评分、指标公式、复算脚本、可追溯到表图的数据。最后提交全部实验数据的交付形式、受控访问和学校要求待确认。作者验收须记录日期、执行命令、独立生成的产物、预设容差、偏差及解释，以及本人对输入、时点、泄漏防范、分母和适用范围的说明。
- 已存哈希用于校对留存文件。已有数值容差仅覆盖记录指定的环节。未记录的重复训练容差由作者在运行前按单位、聚合层级与硬件条件单独确认。结果接近、指标复算、检查点重放、重新训练和端到端复现分别登记。

## EXP-00 · 数据与锚点构建

- **问题与用途。** 为 H1–H5 提供可追溯的数据基础，说明原始硬度标签与工艺时序怎样对齐。无独立假设判定。
- **输入与入口。** 主工程 `MSOM data external sharing/` 和 `dataset_v4/`。在独立副本运行 `python analysis/build_dataset_v5.py` 可复查 30 s 版本，`python analysis/build_dataset_v5_60s.py` 构建 60 s 版本并复用公共构建逻辑。核心处理中间件为 `dataset_v5_60s/{hardness_anchor_entered_shifted.csv,machine_60s_no_rtd.csv,feature_spec_v5_60s.json}`。
- **冻结和防泄漏。** 以 Entered_Time 向下取整至分钟，保留 RTD 工程近似。按唯一测量键核对匹配，再按 API 补料生产区间分组，建表与分折均不能因外测结果调整。入口无训练种子。
- **结果、核验与交付。** 核对 460 条锚点、459 条机器分钟匹配、393 条合资格标签／67 个生产区间。按唯一键、计数、事件时序及字段联合复核，收录原始文件、数据对齐和排除账、版本化划分及生成脚本。既有核验为构建审计及两套工程处理文件一致性。独立复算入口和数值容差待作者登记，键与计数要求一致。物理时点对应和原始数据访问仍是障碍。

## EXP-01/02、EXP-X02 · Stage I v0.2 正式主实验

- **问题与用途。** H1 检验固定 Physical 下伪监督增量，H2 检验固定完整伪监督下的结构增量。保留原正式判断，两项均未见稳定支持。实验及机制诊断的身份按原协议登记。
- **入口。** Stage I 工程复用 EXP-00 三件处理文件。在独立副本运行 `python analysis/run_stage1_entered_floor.py prepare --out "<复现输出>"`，将 `prepare` 换为 `smoke` 可作冒烟；各折用 `fold --fold <1至5> --out "<复现输出>"`，最后用 `summarize --out "<复现输出>"`。机制开关为 `--mechanisms`，按冻结协议确定执行范围。
- **协议和结果。** `save/analysis/stage1_entered_floor_v02/` 的 `protocol.json`、`cohort_audit.csv`、`fold_assignment.csv`、`predictions.csv`、`metrics.csv`、`contrasts.csv`、`complete.json`。5 个外折，优化种子 0/1/2，随机结构种子 20260710–20260714。Teacher 在 fit 内按区间交叉拟合，HGB/RF bootstrap 成员中位数，双门控及降权；Student 由 validation 选择检查点，最多 80 epochs，patience 12。外测标签只用于评估。
- **复算与交付。** 区间等权 MAE 为各区间内 `mean(abs(y-yhat))` 再取算术平均，改善量按冻结对照的基线误差减处理误差，保留单区间退化。既有核验涉及 285 个 Student 运行与 23,580 条外测预测。交付 Teacher 折内名单、门控与损失、Student 模型及 5 折逐窗预测。仓库有原汇总入口，但作者独立复算脚本与重复训练容差尚待登记。冻结实用阈值 δ/τ 仍待原决策流程确认。

## EXP-X07 · 位置编码与时间轴控制重验

- **问题与用途。** 解释 H1/H2 对冻结实现的敏感性，属同源探索。复用 EXP-00 和 v0.2 的折、种子、协议与旧检查点，修正版本以独立产物保留。
- **入口与结果。** Stage I 工程 `python analysis/run_stage1_exp_x07.py freeze`，随后以同一脚本执行 `preflight`、各折 `fold --fold <1至5> --attempt 1`，再执行 `python analysis/summarize_stage1_exp_x07.py`。预检入口 `analysis/test_stage1_time_axis_model.py`；产物位于 `save/analysis/stage1_entered_floor_v02_time_axis_sensitivity/`。
- **核验与交付。** 使用相同的 MAE、配对区间对照及验证 MSE `mean((y-yhat)^2)`。报告已有旧实现首折 21 次核对及 105 个修正检查点重放。报告记录修正重放预测与验证 MSE 差为 0；端到端重复训练验收阈值待登记。交付旧＋新实现哈希、合成测试、训练及重放日志、逐窗预测。揭盲历史使其不能充作新独立验证。

## EXP-X10 与 EXP-X11 · 真实标签密度及长预算结构证据

- **X10 用途与入口。** 研究标签数量变化与学习曲线，提供 H1/H2 的同源证据。Stage I 工程 `python analysis/run_stage1_label_density_x10.py freeze` 后用同一入口 `run`，执行 `python analysis/summarize_stage1_label_density_x10.py`。产物 `save/analysis/stage1_label_density_x10/`。只对 fit 标签作 25%/50%/100% 子集，子集种子 202611301/202611302/202611303，与模型优化种子分开。既有报告核对 270 个固定 704 步检查点的预测数组，比较差为 0。
- **X11 用途与入口。** 固定预算下比较结构，避免把训练步数和结构差异混为一谈。Stage I 工程 `python analysis/run_stage1_structure_x11.py freeze`，同一入口各折 `fold --fold <1至5> --attempt 1`，然后 `python analysis/summarize_stage1_structure_x11.py`。产物 `save/analysis/stage1_structure_long_budget_x11/`。固定 80/704 步及其验证选择口径分别留存。已有 105 条新训练迹线核验，以及 420 个新检查点和 60 个复用检查点的核验记录。
- **共同交付。** 用 EXP-00 处理文件与 v0.2 原划分，保持验证和外测原角色。复算使用 `analysis/audit_stage1_final_evidence.py`、上述汇总入口和原始逐窗预测，比较区间等权 MAE 与配对差。交付子集清单、预算、种子、复用键与哈希、模型及预测。原审计的哈希和观测差用于对应操作。端到端容差待登记。方案 B 的论文采纳待导师确认。

## EXP-03P/03/04 · D12 严格预动作五折联跑

- **问题与用途。** H3 名义优化与离轨诊断、H4 历史观察动作上的校准。主工程读取 EXP-00 数据、严格预动作输入、各折 fit 候选库及角色清单；锚前一整分钟为输入上界，候选动作字段必须经时点审查。
- **入口。** 主工程 `python analysis/run_exp03p_entered_floor.py freeze` 及 `smoke` 对应前置处理；恢复冻结 **r2** 输入，历史前缀 `save/analysis/exp03p_entered_floor_v1_r2/`。用 `python analysis/run_stage23_d12.py train --out "<复现输出>"`，依次改阶段为 `replay`、`calibrate`、`test`，同一输出目录；汇总 `python analysis/summarize_stage23_d12.py --out "<复现输出>"`。
- **协议和结果。** 原 `save/analysis/stage23_d12_r2_full/` 的 `execution_protocol.json`、`independent_replay.csv`、`predictions_blind.csv` 和 `test_observed_intervals.csv`。75 个模型，训练与验证按折分开，独立校准每折 14 个区间，393 条外层观察动作，优化种子按冻结清单逐折核对。保留 r1 失败档，r2 不覆盖 r1。
- **公式、验收与交付。** 名义硬度改善为观察动作代理预测与目标的绝对差减候选代理预测与目标的绝对差。联合支持距离仅诊断离轨。校准评价用观测覆盖均值与区间宽度。归档独立重放阈值 `1e-5 kp`，最大差 `6.79e-7 kp`；选模容差不是复现阈值。交付候选来源、盲态预测、检查点和重放证据、校准角色及真值对照。真实反事实响应与独立工况验证仍缺，不能把预测改善当作实际决策收益。

## D13 · Stage I–II 严格预动作结构桥接

- **问题与用途。** 检查 Stage I 的监督策略迁入 Physical 严格预动作代理时，是否仍可用于 Stage II 分析。复用 D12 候选与角色，两臂新训练 Physical 代理，5 折×3 种子×2 臂，固定 704 步及验证选择两类检查点，共 60 个。Teacher 仅在 fit 内按区间交叉拟合。
- **入口与结果。** Stage I 工程运行 `python analysis/run_stage12_bridge.py freeze`，顺次用 `synthetic`、`smoke`、`smoke_replay`、各折 `fold --fold <1至5>`、`replay`。以 `python analysis/summarize_stage12_bridge.py pretruth` 先封存盲态数据，再使用 `evaluate`。独立核验入口 `analysis/verify_stage12_bridge.py`。原结果在主工程 `save/analysis/stage12_physical_bridge_v1/` 及 `stage12_physical_bridge_v1_verification/`。后续 Physical 校准保存在 `physical_stage3_d13_v1/`，另有校准角色。
- **验收与交付。** 观察动作误差用区间等权 MAE；未实施候选使用模型内名义指标及支持距离。既有封存核验 354 份文件及 60 个检查点，合成与重放须按对应记录理解；`1e-5 kp` 是规定检查的容差，存档重放差约 `3.55e-15 kp`。交付两臂输入契约、训练、预揭盲及复算证据。历史候选缺真实响应，论证仅覆盖原数据与候选范围。

## D15 · Stage III U0–U3 不确定性尺度

- **问题与用途。** 比较 H4 的尺度与区间表现，并保留稳健排序的模型条件下证据。D12/D13 模型与 D14 冻结资格和候选提供输入。跨拟合 HGB/RF 只用 fit，4 个内折×3 个种子按每外折两类教师共 120 次拟合。独立 calibration 设置阈值，历史 test 只作评估。原报告记载 393 条外测观察、400 条校准角色记录。
- **入口与结果。** 主工程在复现副本用 `python analysis/run_stage3_u23.py freeze --tag run_v2`，依次执行 `smoke`、`build`、`calibrate` 并显式指定 `--tag run_v2`，再运行 `python analysis/evaluate_stage3_u23.py --tag run_v2`。原 `save/analysis/stage3_u23_d15_20261204/protocol.json` 与 `run_v2/{independent_verification.json,thresholds.csv,coverage_summary.csv}`，保留原 `run_v1` 失败记录。
- **公式、核验与交付。** 分数 `abs(y-yhat)/sigma`，按原协议使用组内最大分数或池内分数的有限样本顺序统计量 `q`，区间 `[yhat-q*sigma,yhat+q*sigma]`。覆盖为观测落入区间的比例，宽度为 `2*q*sigma`。保留各组分母、U0–U3 与敏感性臂各自身份。已有独立核验文件。数值复跑容差及从冻结预测独立重算的作者入口待登记。交付角色、尺度、阈值、盲态评分与结果。集合条件下的最坏值尚需按 F04 另行设计评价。

## EXP-05Q · Stage IV 历史 3A/3B 双 NO_GO

- **问题与用途。** 检查既有候选动作能否作为逆优化的历史资格证据，说明 H5 验证缺口。两项均属历史资格检验。3A 以冻结 Stage II 候选及观察动作评分为输入；3B 使用已归档的 Fill 事件、其候选及 3A 来源。追溯 `save/analysis/stage4_history_audit_20261204/` 和 `independent_verification.json` 中两条完整来源链，核对试次、生产区间和历史数据角色。
- **入口。** 主工程的 3A/3B 候选生成入口分别为 `analysis/evaluate_dataset_v5_60s_final_candidate_framework.py`、`analysis/evaluate_dataset_v5_60s_fill_change_event_framework.py`，源协议为 `save/analysis/dataset_v5_60s_final_candidate_stage3_source_protocol.json` 和 `save/analysis/dataset_v5_60s_fill_change_event_formal_protocol.json`。候选评分恢复后，入口分别为 `python analysis/evaluate_dataset_v5_60s_stage3_inverse_rationalization.py --stage2_tag stage3_source --result_tag "<隔离标签>"`、`python analysis/evaluate_dataset_v5_60s_fill_change_event_io.py --source_tag "<3A结果标签>" --result_tag "<隔离标签>"`。入口缺少部分历史上游的完整日志和检查点。上述命令说明参数连接方式；应先从原档确认标签、历史参数和随机种子再执行。
- **公式与核验。** `regret=J(a_obs)-min_a J(a)`，`rank=1+count(J(a)<J(a_obs)-1e-12)`，Top2 为 `rank<=2`。3A 按原协议聚合试次，3B 保留试次内生产区间等权口径。3A 质量主导 0/15，低于 8/15，`NO_GO_STOP_AFTER_STAGE3A`；3B Top2 3/5，低于 4/5，`NO_GO_EVENT_STAGE3B`。排名阈值是比较规则，重新训练容差未登记。交付原候选与观察动作评分、资格标签、冻结阈值、聚合与独立验算记录。现有核验覆盖保留产物与指标复算。历史训练端到端存在断点，独立 CIO 实验尚无 H5 验证证据。

## 共享阅读入口

- [Stage I 协议与证据整合](reports/stage-i-evidence-integration.md)
- [X07 时间轴](reports/exp-x07-time-axis.md)
- [X10 标签密度](reports/exp-x10-label-density.md)
- [X11 长预算结构](reports/exp-x11-structure.md)
- [D12 五折](reports/d12-five-fold.md)
- [D13 结构桥接](reports/d13-structure-bridge.md)
- [D14 Press 资格](reports/d14-press-eligibility.md)
- [D15 不确定性尺度](reports/d15-u0-u3.md)
- [Stage IV 历史与 CIO](reports/stage-iv-cio-feasibility.md)
- [共享证据索引](EVIDENCE_INDEX.md)
- [配置恢复清单](../configs/RESTORE_MANIFEST.md)
