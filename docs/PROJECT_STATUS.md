# CPM control 项目状态

最后更新：2026-12-09（北京时间）

本页为仓库阅读版。日期沿用原管理文档。已整理的核心报告可直接阅读。其余报告、产物和代码通过证据索引定位。 [核心研究报告](reports/README.md)

当前事实入口。研究承诺见[开题终版](EVIDENCE_INDEX.md#e001)和[导师路线图](EVIDENCE_INDEX.md#e002)。跨阶段审计核对源文档、代码、冻结配置、日志及逐样本产物。Stage I 的 11 月 30 日控制重验单列为 [EXP-X07](reports/exp-x07-time-axis.md)。历史报告见[10 月核验](EVIDENCE_INDEX.md#e004)、[11 月研究回顾](EVIDENCE_INDEX.md#e005)及[归档状态](EVIDENCE_INDEX.md#e006)。

## 开题评审与当前研究响应

开题评审提出细化研究思路和方案、加强数值验证。反馈原文、现有证据和剩余问题见 [评审意见与响应](../docs-background/Proposal_Review_Feedback.md)。H1–H5 与当前路线的口径对照见 [研究基线](../docs-background/RESEARCH_BASELINE.md)。这是背景材料补录，实验进度沿用下文。

## 2026-12-09 导师正式回复与当前优先级

[会议记录与导师回复原文](meetings/2026-12-08-supervisor-meeting.md)为最新依据。12 月 8 日初步理解随原记录保留。F01 核查模型选用与实际物流结构的对应，F02 凝练独立于已有网络的研究贡献，F03 用误差分解说明分析范式，F04 设计预测精度与最坏情形决策表现的统一评价，F05 要求作者本人验证、复现、解释及负责。

当前 P0 为核心实验本人验收及三类误差分析框架设计。已有核验仅按各报告保留实际范围，包含 AI 辅助的文件复查、检查点重放或指标复算。[核心实验复现清单](CORE_EXPERIMENT_REPRODUCIBILITY.md)所列实验的研究者本人理解与独立复现尚无验收登记。正式与探索性实验、负结果及 Stage IV 双 NO_GO 的证据状态沿用各原协议。

## 2026-12-08 导师反馈与当前待解决问题

以下保留 12 月 8 日的初步登记，当前口径以本页 12 月 9 日更新为准。

导师进度汇报反馈 F01–F04 已登记，当前为待讨论和设计阶段。[导师会议记录](meetings/2026-12-08-supervisor-meeting.md)

- **F01／F02。** 说明物理结构的工艺依据与解释边界，凝练创新点，并梳理 Stage I–IV 的研究问题、递进关系和证据出口。
- **F03。** 明确 Stage II–III 的评价基准，区分历史观察动作的真实预测误差、未实施候选的模型条件结果，以及需要独立响应证据的实际决策误差。
- **F04。** 联合支持距离用于离轨诊断。名义表现损失与不确定集合内最坏情形决策表现的权衡待设计。

方法问题见 [研究决策](RESEARCH_DECISIONS.md)，待设计工作见 [实验计划](EXPERIMENT_PLAN.md)，写作缺口见 [论文状态](THESIS_STATUS.md)。本次无新增实证或已确认方法决策。

## Stage 0–IV 进度

| 阶段／实验 | 计划与已实现方法 | 已运行结果、核验结论及缺口 |
|---|---|---|
| Stage 0 · EXP-00 | DatasetV5 60 s 机器网格、固定 RTD、同 Batch 窗口、原始录入锚点与分组清单已实现。 | 460 条零偏移锚点中，459 条关联机器分钟且关键字段齐全，393 条通过窗口检查，覆盖 67 个 API 补料间生产区间。每条有效测量恰好一次外测，折内角色按 Batch 互斥。单位 kp，每次为 10 片平均硬度。录入时刻的物理对应及决策时点语义仍待核实。 [数据构建](EVIDENCE_INDEX.md#e007) · [迁移审计](EVIDENCE_INDEX.md#e008) · [入组清单](EVIDENCE_INDEX.md#e009) · [折分清单](EVIDENCE_INDEX.md#e010) · [数据论文](EVIDENCE_INDEX.md#e011) |
| Stage I · EXP-01/02/X02 | v0.2 交叉拟合 Teacher、完整伪监督、五个 Random-group 与机制消融已实现。 | 五外折已运行并复核，285 次 Student 训练（240 主矩阵、45 机制）、23,580 条外测预测。H1/H2 主比较缺少稳定优势证据，保留强树基线、配对差与失败区间。 [入口](EVIDENCE_INDEX.md#e012) · [配置](EVIDENCE_INDEX.md#e013) · [日志](EVIDENCE_INDEX.md#e014) · [完成标记](EVIDENCE_INDEX.md#e015) · [重跑审计](EVIDENCE_INDEX.md#e016) |
| Stage I · EXP-X07 | D08 已确认。同一 v0.2 协议冻结时间轴修正版、预检旧实现及复用来源。 | 105 次修正版训练、8,253 条新外测预测和 3,537 条复用基线已运行并核验。H1/H2 未见稳定优势，沿用已查看的外测仅作探索性实现敏感性。 [报告](reports/exp-x07-time-axis.md) · [冻结协议](EVIDENCE_INDEX.md#e017) · [完成标记](EVIDENCE_INDEX.md#e018) |
| Stage I · EXP-X08／EXP-X09 | 修正版 Physical 的固定步与验证选中预算桥接、RF 四组工艺信息消融。 | 均已运行并核验。预算交互在固定、选中口径分别为 −0.088011、−0.030593 kp。RF 在 Press 上加 Blender 的差为 −0.042136 kp，继续加入 Feeder 为 +0.005710 kp、区间跨零。仅作已查看外测上的探索性分析。 [报告](reports/exp-x08-x09-budget-inputs.md) |
| Stage I · EXP-X10 | 同一外折的 25%／50%／100% 真实标签学习曲线，三套嵌套标签子样本。Physical 在两个端点对照完整 1× 伪监督。 | 270 条神经轨迹，30 个新 RF、5 个复用 RF，1,080 个检查点。已核验隔离、输出哈希、指标及固定 704 步检查点回放。已查看外测上的探索性机制分析。 [报告](reports/exp-x10-label-density.md) · [冻结协议](EVIDENCE_INDEX.md#e021) · [完成标记](EVIDENCE_INDEX.md#e022) |
| Stage I · EXP-X11 | X10 100% 标签、1× 伪监督、704 步。固定 704 为主，完整并列固定 80 与两个验证选中口径。 | 105 条新轨迹与 420 个新检查点已核验。Physical 15 条及三项树基线复用通过。固定 704 步 Physical 相对五个 Random-group 平均差为 −0.047802 kp，描述性 95% 区间 [−0.081054, −0.016168]，44/67 区间和 3/5 折改善。验证选中 ≤704 方向一致，Single-stream 对照区间跨零，三项树基线领先。属于已查看外测上的探索。 [报告](reports/exp-x11-structure.md) · [配置](EVIDENCE_INDEX.md#e024) · [完成标记](EVIDENCE_INDEX.md#e025) |
| Stage I · EXP-X01/X03/X04 | 历史 A／B 和 C／D 扩展，以及同一 v0.2 队列上的 Physical 预算和剂量探索均已运行。 | 11 月 25 日新增两组探索留档，见下节。旧扩展按各自 matched-CU 验证与外测协议解释。不同协议不可合并计入主矩阵。 |
| Stage II · EXP-03P/03 | 旧 60 s 严格预动作候选框架已实现。状态只用 Feeder／Blender 历史，Fill Depth t=−60 s 为独立历史代理。3 seeds × 5 GroupKFold、隔离 fit/validation/calibration/test，候选取 30 个 fit 近邻的 q10/30/50/70/90，动作支持 q05–q95。旧 Student 的伪监督来自 HGB/RF 预测均值与分歧门控。 | 正式产物 45 条模型逐折记录。Action Stage／HGB／RF 历史动作 MAE 为 0.5505／0.5584／0.5541 kp。2,721 条候选记录的基础支持通过率 72.44%，严格门槛通过率 45.61%。greedy／risk／worst-case／consensus 接受率 42.88%／40.54%／43.24%／52.79%。支持模型条件排序与筛选。此行为历史协议记录。后续同源严格接口联跑见下方 D12 记录。 [入口](EVIDENCE_INDEX.md#e026) · [配置](EVIDENCE_INDEX.md#e027) · [候选](EVIDENCE_INDEX.md#e028) · [预测](EVIDENCE_INDEX.md#e029) · [策略](EVIDENCE_INDEX.md#e030) |
| Stage III · EXP-04/X05 | 旧 60 s 实现 alpha=0.1 的普通绝对残差全局分位数和联合状态—动作空间 20 近邻局部宽度。旧 30 s 实现独立 sample-pooled／batch-max。 | 60 s 历史观察动作的经验覆盖率为 Action Stage 92.43%、HGB 91.89%、RF 92.79%，对应平均全局半宽 1.8277／1.6393／1.6882 kp。旧 30 s must_keep RF batch-max 平均覆盖 96.27%、最差折 87.80%、平均总宽 4.2613 kp。此行为历史协议记录。后续 60 秒分组校准和尺度比较见下方 D12、D15 记录。没有未实施候选的真实覆盖证据。 [60 s 入口](EVIDENCE_INDEX.md#e026) · [60 s 预测](EVIDENCE_INDEX.md#e029) · [60 s 汇总](EVIDENCE_INDEX.md#e031) · [30 s 入口](EVIDENCE_INDEX.md#e032) · [30 s 汇总](EVIDENCE_INDEX.md#e033) |
| Stage IV · EXP-05Q/05P/05 | 逆优化前置资格检验已实现并运行。绝对 Fill 用 q5＋base-support（q9／q19 为敏感性），变化事件用 clean_0p05（同 Batch 单分钟绝对变化大于 0.05 mm，清洗与 change／hold 配平）。两者用步长 0.01 与 500 个随机单纯形参照。 | 绝对水平 395／555 条 seed-sample 记录可用，learned／movement-only regret 为 0.0398／0.0373，top-2 为 90.91%／93.80%，15／15 个权重配置由 movement 主导，判决 `NO_GO_STOP_AFTER_STAGE3A`。变化事件 change-only learned regret 0.3752，movement／equal／random 为 1.7648／0.5650／0.5619，regret 5／5 折胜三者，top-2 3／5 低于 4／5 门槛，判决 `NO_GO_EVENT_STAGE3B`。47 个测试生产区间、210 条 change seed-records。独立 regret 校准、相容集合、改善证书、完整 CIO 结果和 H5 独立风险证据待补。 [绝对代码](EVIDENCE_INDEX.md#e034) · [配置](EVIDENCE_INDEX.md#e035) · [结果](EVIDENCE_INDEX.md#e036) · [事件代码](EVIDENCE_INDEX.md#e037) · [配置](EVIDENCE_INDEX.md#e038) · [结果](EVIDENCE_INDEX.md#e039) |

## Stage I 正式结果与探索

- **v0.2 有效设置（EXP-00/01/02/X02）。** 原始 Entered_Time、向下取整的 60 s 网格、三个同批窗口各 13 步，Feeder／Blender／Press 输入 5／4／4 变量，固定 RTD 180／60／60 s。按 Batch 五外折，外训第一份 GroupKFold(4) 划分 fit／validation，fit 内另作四折交叉拟合。每内折 30 次按 Batch Bootstrap，HGB/RF 共 60 成员。每外折候选至多 3,000，排除真实标签同窗；用分歧和 spread 双 q75 门控、0.5 基础权重按 spread 降权。仅真实 fit 拟合共用 Student 预处理。Adam 学习率 0.0015、权重衰减 0.0001、子批上限 32、最多 80 轮、patience 12，验证标准化 MSE 选 checkpoint。优化种子 0/1/2，随机分组种子 20260710–20260714。环境和变量名单见[冻结配置](EVIDENCE_INDEX.md#e013)。生产区间等权 MAE 为主，95% 区间按配对生产区间重采样，外折训练有重叠。
- **H1（EXP-01）。** Physical 批次等权 MAE 0.698203 → 0.690603 kp，差 −0.007600，描述性 95% 区间 [−0.025390, 0.009579]，3／5 折、30／67 区间改善。最大单区间退化 +0.213831 kp（Batch_ID 41），完整组最高绝对 MAE 2.100314 kp（Batch_ID 5）。稳定增益证据不足。 [指标](EVIDENCE_INDEX.md#e040) · [配对差](EVIDENCE_INDEX.md#e041) · [逐区间差](EVIDENCE_INDEX.md#e042)
- **H2（EXP-02）。** Physical 减五个随机分组各自误差的平均为 −0.012474 kp，描述性 95% 区间 [−0.030602, 0.004566]，4／5 折、32／67 区间占优。五组各自区间跨零，Flat 和 Single-stream 点估计更低。稳定工艺分组优势证据不足。 [指标](EVIDENCE_INDEX.md#e040) · [配对差](EVIDENCE_INDEX.md#e041) · [逐折差](EVIDENCE_INDEX.md#e043)
- **基线与机制（EXP-01/X02）。** 同协议 HGB、RF、Bootstrap Teacher 批次等权 MAE 为 0.544496、0.524044、0.512018 kp，低于所有 Student。Physical 四种伪监督配方相对真实标签基线的描述性区间均跨零。门控与真实误差的关系折间异质，独立筛选增益仍需等保留量对照。δ／τ 待确认。 [预测](EVIDENCE_INDEX.md#e044) · [指标](EVIDENCE_INDEX.md#e040) · [配对差](EVIDENCE_INDEX.md#e041)
- **历史扩展（EXP-X01）。** A／B 使用 matched-CU 加候选包弱监督，C／D 以 entered-only 作为训练敏感性比较，两组验证／外测均用 matched-CU。历史验证队列为 185 条／61 个生产区间，四个实验组各有 60 条 model×seed×fold 记录。Physical 旧汇总 MAE 各为 0.7472 → 0.6347 和 0.7457 → 0.6340 kp；旧模型只用一个随机分组，OOB 用于诊断。文件索引包含四组 runs／summary／protocol／predictions。 [运行脚本](EVIDENCE_INDEX.md#e045) · [历史结果索引](EVIDENCE_INDEX.md#e004)
- **预算桥接（EXP-X03，2026-11-25）。** 固定 v0.2 队列、划分和伪标签。80／704 步上限均每 8 步用验证 MSE 选择，无早停。30 条轨迹、60 个检查点、4,716 条预测。短预算伪监督差 −0.009146 kp [−0.023842, 0.004411]，长预算 −0.048700 kp [−0.074131, −0.025439]，交互差 −0.039554 kp。描述性结果显示更长预算下有更大增益，并包含更多检查点的选择机会。 [入口](EVIDENCE_INDEX.md#e046) · [日志](EVIDENCE_INDEX.md#e047) · [协议](EVIDENCE_INDEX.md#e048) · [配对结果](EVIDENCE_INDEX.md#e049) · [既有独立审计](EVIDENCE_INDEX.md#e050)
- **权重剂量（EXP-X04，2026-11-25）。** 固定 704 步与伪标签清单，复用桥接仅真实标签和 1× 预测，新增 3.68×、7.72× 两档未截断剂量，共 30 条新轨迹、4,716 条全组预测。四组批次等权 MAE 为 0.661608／0.612909／0.603220／0.586072 kp。三个剂量间配对区间均跨零，相对 1× 的最大单区间退化分别为 +0.229316／+0.357113 kp（第 5 折 Batch_ID 4），各档 MAE 仍高于冻结 Bootstrap Teacher。两组 11 月 25 日比较都使用已查看的外测，正式 H1/H2 沿用 v0.2。 [入口](EVIDENCE_INDEX.md#e051) · [日志](EVIDENCE_INDEX.md#e052) · [协议](EVIDENCE_INDEX.md#e053) · [配对结果](EVIDENCE_INDEX.md#e054) · [既有独立审计](EVIDENCE_INDEX.md#e055)

## 文档冲突与后续

**2026-12-06 Stage I 方案 B 证据整合。** 作者拟采用修正版固定 704 次主配置，导师确认待记录。X10 与 X11 共用的完整 Physical 60 个检查点和 4,716 条预测已核验，H1/H2 可共用该臂。固定 704 次配对 ΔMAE 分别为 −0.057067／−0.047802 kp。X08 的真实标签抽样和曝光不同，仍作为预算敏感性。原 v0.2 正式结果与历史编号保留，方案 B 属同源探索，无新增训练。 [证据整合报告](reports/stage-i-evidence-integration.md)

**2026-12-04 Stage IV 只读核验。** 3A 主规格的 395 个可用 seed-record 对应 150 条独立测量，质量主导 0/15 是原 NO_GO 原因。3B 的 210 条可用变化 seed-record 对应 92 个分钟／45 区间，均在高 Fill 且相邻两端活动；Top-2 在旧第 2、5 折未同时胜三基线。92 个变化仅 1 个与 D12 动作桶精确重合。已有产物缺真实命令、逐决策反馈和独立候选风险，D12–D15 角色也未预留独立 regret-calibration。两项历史判决保留，未新增训练、逆优化或校准。 [Stage IV 审计报告](reports/stage-iv-cio-feasibility.md)

**2026-12-04 Stage III 核心实验收尾（D15，EXP-04）。** U0–U3、两种 Validation q90 敏感性及 G2 双活动口径已运行并核验。完成 120 次辅助树拟合和 360 个阈值。Physical-Bootstrap 的 90% Batch-max U1/U2/U3 覆盖 388/385/387 个观察动作（共 393），平均总宽 8.063/7.222/6.601 kp，原报告所列生产区间的最低覆盖仍在。新增分量的配对残差关联增量区间均跨零。H4 部分支持，全部为同源探索。Stage IV 两项 NO_GO 保留，Stage II–III 核心结果冻结。 [结果与核验报告](reports/d15-u0-u3.md)

**2026-12-04 Press 资格、经验移动及预测信息敏感性（D14，EXP-X12/X13）。** 两项五折实验已运行并核验，保留 393/370/299 身份。前桶活动 340 条，14 分钟全活动 338 条。原 23 个高移动状态（含原稳健仍跨水平的 14 个）在 G1–G3 均弃权。Physical-Bootstrap 主稳健 G2 推荐 256/393，G3 q95/q99 为 113/393、222/393；固定高 Fill 共同 271 条上的含罚平均模型内收益为 0.0567、0.0027、0.0129 kp。RF/HGB 的 A2−A1 区间等权误差差在高 Fill 层为 −0.1808/−0.1987 kp，五折方向一致，低层描述性区间跨零。归为同源探索。发布时延、设备可执行性及独立验证待确认。D12/D13 保留，U2/U3 待完成，Stage IV 两项历史 NO_GO 保留。 [结果与核验报告](reports/d14-press-eligibility.md)

**2026-12-03 Press 工况分层只读复算。** 393 条中高/低 Fill 340/53，前桶活动身份在本队列逐条一致。高层 RF/HGB 的 Fill 配对 MAE 差 −0.181932/−0.198669 kp，低层不稳定。Physical-Bootstrap 在 90% U1 Batch-max 两层观察覆盖均与 Real 相同，等区间宽度差高/低为 −0.942/−4.300 kp。虽稳健移动减少，低层含罚成本仍明显退化。保留 393/370/299 及逐区间结果，按同源探索登记。 [Press 工况分层与质量代理证据敏感性分析](EVIDENCE_INDEX.md#e060)

**2026-12-03 MSD LOGBOOK 与生产工况关联审计。** 六页原始日志共核验 94 个正文单元；三段低 Fill 共 900 分钟，6 边界均无明确 Fill 调节原因。低水平有 58 条硬度录入，其中 53 条在 D12 队列；25 条冻结近时 CU 配对也在低段。23 个高移动状态及持续跨水平的 14 个已逐例回查。Entered Time 保留录入锚身份，LOGBOOK 只作事后证据。 [MSD LOGBOOK 与生产工况关联审计](EVIDENCE_INDEX.md#e061)

**2026-12-03 Physical 代理 Stage III 与候选失效诊断（D13 衔接）。** 两个固定 704 代理的 80 个阈值和 6,288 个观察动作区间已复算。90% U1 Batch-max 两臂覆盖同一 388／393 个观测、64／67 个完整区间，Bootstrap 平均总宽 8.063 kp，Real 为 9.411 kp。D13 高移动 23 个均处低 Fill 且动作参照桶未活动，稳健策略仍有 14 个 Hold 越带状态跨水平选点。结果按同源探索登记。 [Physical 共形校准与候选失效诊断](EVIDENCE_INDEX.md#e062)

**2026-12-03 Stage I–II 结构代理桥接（D13）。** 合成及首折冒烟通过，五折三种子已运行，30 条训练轨迹和 60 个检查点已核验。固定 704 步时 Physical-Bootstrap 减 Physical-Real 的外测区间等权 MAE 差 −0.067704 kp，五折方向一致，45／67 区间改善，最差区间退化 +0.397901 kp。两臂在 D12 共同库 370 个可用状态上换选 131 个，含移动罚的总体模型内结果保留负值。Calibration 真值未读取，后续预留独立 Physical-Bootstrap 校准。 [结构代理桥接实验结果与核验报告](reports/d13-structure-bridge.md)

**2026-12-03 Stage I–II 结构代理桥接可行性审计。** 源码和角色核查确认 D12 每外折的 14 个 Calibration 区间全部属于对应旧 Stage I Physical 的 Fit。设计草案拟保留 Feeder／Blender 相邻融合、独立 Fill 条件与原回归头；仅真和 Bootstrap 增强两臂均须按 D12 从头拟合，D12 三家族及候选结果保留为冻结参照。尚未启动桥接实验。 [审计与实验设计](EVIDENCE_INDEX.md#e064)

**2026-12-03 Stage II–III 五折联跑（EXP-03P/03/04，D12）。** 已核验 75 个模型、393 条外测、40 个校准阈值及 3,144 个观察动作区间。主代理区间等权外测 MAE 0.540274 kp，五折为 HGB/RF/RF/RF/RF。主名义策略可用 370／393，质量改善 +0.332171 kp、联合距离差 +0.065471；观察动作的区间等权距离—误差相关 0.071942，描述性区间跨零。90% Batch-max 的 U0/U1 区间等权覆盖 98.25%／98.60%，平均总宽 3.939／6.203 kp。H3/H4 部分支持，按同源探索登记。校准分组工程修复和首轮失败日志已归档。 [五折联跑实验结果与核验报告](reports/d12-five-fold.md) · [联跑入口](EVIDENCE_INDEX.md#e066) · [汇总入口](EVIDENCE_INDEX.md#e067)

**2026-12-03 EXP-03P／D12 协议冻结与第一外折冒烟。** 已核验五外折角色及第一折 seed 0 合成和 Fit／Validation 验收。Fit 149、Validation 79 条硬度参与计算，Calibration 和 Test 真值屏蔽。RF 单线程版本回放通过；保留原并行 RF 首轮回放失败日志。Validation 中 RF／HGB 加入 Fill 后的区间等权 MAE 差为 −0.206195／−0.278379 kp，候选和合成校准接口通过。完整 H3/H4 联跑待执行。 [冒烟测试报告](EVIDENCE_INDEX.md#e068)

**2026-12-03 EXP-03P 前置审计。** 按拟议严格时点将 Blender 历史提前一桶，逐行核对 393 条、67 个生产区间的窗口连续性、同批及两桶 Fill。五外折拟划入各 14 个校准区间，90% Batch-max 取最大校准分数。动作命令语义、桶发布时延及联跑协议待作者确认，本轮未启动实验。两项历史 Stage IV NO_GO 判决继续保留。 [前置审计与实施方案](EVIDENCE_INDEX.md#e069)

**2026-11-30 Stage I 位置编码修复与同协议核心重验（EXP-X07／D08）。** 修正版合成与 fit 的不变性验收通过。旧实现第 1 折 21 次运行的验证曲线、检查点选择及曝光精确复现。五折 105 个新检查点独立回放后，验证 MSE 与外测预测最大差均为 0。修正版 H1 的区间等权 MAE 差 −0.003531 kp，描述性 95% 区间 [−0.025271, 0.021849]。H2 对五个随机分组平均差 −0.010978 kp，区间 [−0.036617, 0.012107]。新旧效应差分别为 +0.004068、+0.001496 kp，区间均跨零。原 v0.2 保留，Stage II 归档候选的独立 Action Stage Student 不依赖旧 PE。 [修复范围](EVIDENCE_INDEX.md#e070) · [执行报告](reports/exp-x07-time-axis.md) · [配对结果](EVIDENCE_INDEX.md#e071)

**2026-11-30 Stage I 预算与工艺信息诊断（EXP-X08/X09／D09）。** X08 完成 30 条 704 步连续轨迹，对 120 个检查点独立回放，验证 MSE 和预测最大差均为 0。长预算伪监督对照的固定步、验证选中差分别为 −0.085050、−0.031820 kp，仍有区间退化。X09 运行 15 个消融模型并在五折验证全阶段 RF 可复用。两实验配对结果均已复算。标签密度后续见 EXP-X10。 [报告](reports/exp-x08-x09-budget-inputs.md)

**2026-11-30 Stage I 标签密度诊断（EXP-X10／D10）。** 固定第 704 步，Physical 仅真组从 25% 到 100% 的区间等权 MAE 降低 0.195281 kp，5/5 折改善，对 RF 的差距缩小 0.137191 kp。25% 减 100% 的伪监督效应差在固定 704 步为 −0.061495 kp，描述性 95% 区间 [−0.109603, −0.016983]，在 704 步内验证选中时为 +0.034474 kp，[0.004327, 0.064474]。已独立回放 270 个固定 704 步检查点，验证 MSE 和预测最大差均为 0。结论限定于同源已查看外测、当前标签范围和检查点规则。长预算结构对照见 EXP-X11。 [报告](reports/exp-x10-label-density.md) · [配对结果](EVIDENCE_INDEX.md#e072)

**2026-11-30 Stage I 长预算结构对照与收尾（EXP-X11／D11）。** 已核验全部 420 个新检查点和 60 个复用 Physical 检查点。X10 回溯表明，25% 仅真组固定 704 相对验证选中退化 +0.144788 kp，验证选点对密度交互的解释仍属探索。综合判断保留原 v0.2 H1/H2 缺稳定证据及各自后续边界。Stage I 计划中的大规模训练结束，下一依赖为 EXP-03P 协议准备。 [综合证据](reports/exp-x11-structure.md) · [配对差](EVIDENCE_INDEX.md#e073)

**2026-11-30 Stage I 机制审计（EXP-X01/X03/X04）。** 历史 Physical 的伪监督增益在各自 matched-CU 队列上改用区间等权 MAE 后仍存在，B−A 为 −0.12567 kp，D−C 为 −0.12394 kp。历史加伪同时增加混合训练步数和监督权重。复用 X03/X04 的 90 个检查点验证样本顺序敏感性。Physical 的位置编码沿小批次样本轴取位置，外测反序再按键还原后，各运行的平均绝对预测变化中位数为 0.109771 kp。Random-group 共用该实现。新增外测复算按探索登记，现有 H1/H2 结果解释限定为冻结实现及其推断顺序。审计后按 D08、D09 和 D10 分别执行位置编码验收、RF 输入消融和标签学习曲线。 [机制诊断与证据](EVIDENCE_INDEX.md#e074)

| 审计发现 | 当前采用口径 |
|---|---|
| [重跑协议表](EVIDENCE_INDEX.md#e075)首尾仍写“正式实验待重跑”。[10 月核验](EVIDENCE_INDEX.md#e004)写缺交叉拟合与多随机分组。[11 月研究回顾](EVIDENCE_INDEX.md#e005)仍把 0.7472→0.6347 作为 Stage I 主表。 | 保留原文作历史追溯。当前以 v0.2 配置、五折产物及本页为准，A／B、C／D 留作扩展。 |
| 11 月 24 日状态和骨架缺 11 月 25 日两项探索。预算桥接内部 A–D 与历史 A／B、C／D 及开题 A0–A5 字面重叠。 | 用 EXP-X01、X03、X04 及 A0–A5 消歧。增加探索性证据索引，正式主对照维持原协议。 |
| DatasetV5 迁移审计对唯一 Entered Time 锚点保留历史意见。现行 v0.2 采用 Entered_Time，最近分钟旧试算有 394 条。 | 正式主实验记录向下取整的 393 条，物理时间对应仍待证据；旧 matched-CU 和 394 条试算各有原用途。 |
| Stage II／III 均有 60 s 结果，但旧 60 s 下游与 v0.2 不同锚点、输入和 Teacher，旧 30 s batch-max 为独立协议。旧 Stage3A/3B 与现行 Stage III 编号相似。 | 按原协议分列，旧 Stage3A/3B 归入现行 Stage IV 前置资格。工艺段 Stage1/2/3 指 Feeder／Blender／Press。 |
| 开题 H4 与 roadmap H4 的实证目标不同，Stage IV 的资格判断与路线图 minimax 处方范围不同。 | 采用 [D06/D07](RESEARCH_DECISIONS.md) 的来源对照，等待作者确认论文呈现。 |

Stage I–III 核心实验已收尾，EXP-03P/03/04 五折联跑及 D15 尺度扩展均已核验。Stage IV 保留两项历史 NO_GO；独立动作资格、数据角色和风险真值仍待确认。 [五折联跑报告](reports/d12-five-fold.md) · [D15 报告](reports/d15-u0-u3.md)

## 维护规则

更新前备份原版。基于实际产物变更本页阶段状态、配置和结果，保留负结果及历史口径。注明运行状态、核验类型和验证适用范围，数值附可复算路径。改动同步引用对应实验与决策编号。 [EXP-X07 执行前备份](EVIDENCE_INDEX.md#e076) · [位置编码修复前备份](EVIDENCE_INDEX.md#e077) · [机制诊断前备份](EVIDENCE_INDEX.md#e078) · [11 月 27 日更新前备份](EVIDENCE_INDEX.md#e079)
