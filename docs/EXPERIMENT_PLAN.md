# 实验计划与验收

最后更新：2026-12-04（北京时间）

本页为仓库阅读版。日期沿用原管理文档。核心报告链接指向仓库阅读版，其余材料通过证据索引定位。 [核心研究报告](reports/README.md)

[开题终版](EVIDENCE_INDEX.md#e001) §4.6 定义 H1–H5、A0–A5 及指标。[导师路线图](EVIDENCE_INDEX.md#e002) §8–10 补充内外层隔离与对照设计。A0–A5 是递进方法组，实验以 EXP 编号追溯。历史 A／B、C／D 和预算桥接内部 A–D 属于各自协议。优先级 P0 为最近依赖，P1 为前置冻结后的核心实验，P2 为扩展或条件性后续。表中未执行方案与验收口径供作者确认，正式设定以冻结配置为准。

## 必做实验和前置工作

| 实验／优先级 | 开题映射与目的 | 实验组／对照组 | 指标与验收条件 | 状态与结果 |
|---|---|---|---|---|
| EXP-00 · P0 | Stage 0／全链基础。固定时间、样本、特征和分组边界。 | 现行零偏移录入时间＋floor 的 60 s 同批窗口。已保存历史 matched-CU 与旧最近分钟计数供口径核查。 | 记录入组、剔除、时间边界、样本唯一性和每外折角色互斥。每个有效样本恰好一次外测，所有清单和配置可追溯。 | Stage I 队列已核验。Stage II 决策信息时点另见 EXP-03P。[状态和清单](PROJECT_STATUS.md#stage-0iv-进度) |
| EXP-01 · P0 | H1／A1 对 A0。检验筛选、降权的 Bootstrap 伪监督预测增量。 | Physical 完整伪监督 vs 同结构仅真实标签。其余 Student 作补充复制，HGB、RF、Bootstrap Teacher 作独立强基线。 | 同外测键、相同真实标签、预处理与预算上限。报批次等权 ΔMAE、描述性区间、逐折逐区间差、最差退化、样本 MAE 与 R²。δ／τ 待确认。验收包含可复算的无增益结果。 | v0.2 已运行并核验，主假设缺稳定增益证据，待归档图表。 [指标与配对结果](PROJECT_STATUS.md#stage-i-正式结果与探索) |
| EXP-02 · P0 | H2／A2 对 A1。检验工艺结构的分组外预测增量。 | 完整伪监督 Physical vs 五个固定 Random-group，各自误差的均值及逐组；Single-stream、Flat MLP 为结构对照。 | 同伪标签、输入、预算和划分。交付参数量、批次等权 ΔMAE、每组区间与逐折方向，报告跨结构结果，禁止用事后最弱对照总结。 | v0.2 已运行并核验，缺稳定结构优势证据，待归档图表。 [结构对照结果](PROJECT_STATUS.md#stage-i-正式结果与探索) |
| EXP-X07 · P0，已运行并核验 | v0.2 的 H1/H2 位置编码实现敏感性。 | 修正版 Physical 两臂和五个完整伪监督 Random-group，共 105 次训练。按来源哈希及配对键复用 Flat、Single-stream、HGB、RF、Bootstrap Teacher。 | 只替换位置编码。锁定 v0.2 数据和监督，80 轮／patience 12。旧实现第 1 折预检通过后运行核心矩阵，按同区间报告新旧各臂差及 H1/H2 效应差。 | 五折已核验，含冻结哈希、逐样本指标复算和 105 个检查点回放。H1/H2 均缺稳定优势，结果按已查看外测上的探索性验证登记。扩展等待作者确认。 [D08](RESEARCH_DECISIONS.md) · [执行报告](reports/exp-x07-time-axis.md) |
| EXP-03P · P0 | 冻结严格预动作接口并先跑第一外折 seed 0 冒烟。 | 393／67；Feeder 不变，Blender 提前一桶，独立 Fill；HGB／RF／Action Stage 仅真标签，三种子按 Validation 区间等权 MAE 选用。增加树的 State-only 对照与条件响应诊断。 | 合成及 Fit／Validation 验证时点、分组、模型回放、候选、空池、校准接口和动作诊断。 | 已运行并核验五外折、三种子、树 State-only 对照与模型回放。 [五折联跑实验结果与核验报告](reports/d12-five-fold.md) |
| EXP-03 · P1 | H3 名义优化离轨风险。 | Historical、Hold、Random Local、Pure Nominal、Penalized Nominal（主策略），统一候选和支持规则。 | 名义质量改善、联合距离、移动与观察动作真实残差；保留全样本和共同可用分母，联合距离阈值用于分层。 | 已运行并核验 H3 两条证据链，部分支持，保留全样本和共同可用子集。 [五折联跑实验结果与核验报告](reports/d12-five-fold.md) |
| EXP-04 · P1 | H4 局部尺度及分组共形校准。 | U0–U3 交叉 pooled／Batch-max，90% 为主、80% 补充。U3 两树 Fit-OOF 为主，另列两树及三家族 Validation q90。 | 保存精确秩、极值、三种覆盖、宽度、区间评分和支持层。原候选库为主，G2 双口径独立比较。 | D12/D13 U0/U1 及 D15 扩展均已运行并核验，H4 部分支持。Stage III 核心收尾。 [五折联跑报告](reports/d12-five-fold.md) · [D15 结果与核验](reports/d15-u0-u3.md) |
| EXP-05Q · P0 | A5 前置历史资格检验。检验历史动作能否支撑非平凡目标权重。 | 绝对 Fill、变化事件分别比较 learned IO 与 movement-only、equal、random-simplex；保留 quality-only 等辅助对照。 | 按各自冻结协议报 regret、top-2、权重主导、可用记录和跨折门槛。保留原判决和独立敏感性。 | 两组均有正式结果，均为 NO_GO。 [配置与汇总](PROJECT_STATUS.md#stage-0iv-进度) |
| EXP-05P · P0 | H5／A5 前置。确认动作语义与识别条件。 | 核对历史代理与设备可验证的命令、变化／hold 事件、约束。若新增资格试验，保留 EXP-05Q 的关键基线并冻结新的识别规则。 | 留存字段来源、时间可得性、范围和移动约束、事件质量、分组独立性及预定 regret／排序稳定门槛。确认风险事件、分母及独立真值来源。 | 本地原始动作审计已在，command/setpoint 和候选独立真值待确认。新增结果路径待冻结。 [D05/D07](RESEARCH_DECISIONS.md) · [原始动作审计](EVIDENCE_INDEX.md#e084) |
| EXP-05 · P2，条件启动 | H5／A5 对 A4。检验增加目标参数不确定性后的选择性风险。 | 统一冻结候选和预测区间。对比无 CIO 的 A4 与独立 IO-fit／regret-calibration 生成相容集合及改善上下界后的资格判断。minimax 处方范围见 D07。 | 先满足 EXP-05P，再验收批次隔离、regret 校准、相容集合、名义与稳健改善、逐候选 Recommend／Caution／Reject、阈值变化的推荐率—条件风险曲线及样本量。独立风险和代理压力测试分别标注。 | 按开题保留为必检目标，动作资格和独立风险证据不足时记录验证缺口。完整产物未核验，结果路径待冻结。 [D07](RESEARCH_DECISIONS.md) · [阶段状态](PROJECT_STATUS.md#stage-0iv-进度) |

## 可选与历史扩展

| 实验／优先级 | 目的及组别 | 指标与验收条件 | 状态与结果 |
|---|---|---|---|
| EXP-X01 · P2 | A／B 候选包弱监督有／无伪标签，C／D entered-only 训练有／无伪标签；扩展 H1/H2。 | 按原协议报四种 Student 的折种子汇总、逐折方向，标注 matched-CU 外测。 | 已有四组正式历史产物，正文扩展或附录。 [历史证据索引](EVIDENCE_INDEX.md#e004) |
| EXP-X02 · P2 | 伪标签机制。真实标签、朴素、仅门控、仅降权、门控且降权。 | 同 Teacher 池和预算，记录 ΔMAE、候选保留、重复曝光及有效权重，随机对照预先固定，并用新增验证方案。 | v0.2 五组已运行和核验，同保留量随机对照未启动。标签密度探索见 EXP-X10。已跑结果见[状态](PROJECT_STATUS.md#stage-i-正式结果与探索)，新增路径待冻结。 |
| EXP-X03 · P2 | Physical 训练预算桥接。80／704 步各比较仅真实标签与完整伪监督。 | 逐轨验证检查点、配对 MAE、交互差、逐折方向。解释更长训练和更多可选检查点。 | 2026-11-25 探索已运行并核验。 [结果与日志](PROJECT_STATUS.md#stage-i-正式结果与探索) |
| EXP-X04 · P2 | Physical 剂量。704 步仅真实标签与 1×、3.68×、7.72×，复用 X03 长预算参照。 | 配对 ΔMAE、逐折方向、权重暴露和最大单区间退化。剂量验证需独立新数据。 | 2026-11-25 探索已运行并核验。 [结果与日志](PROJECT_STATUS.md#stage-i-正式结果与探索) |
| EXP-X05 · P2 | 独立旧 30 s 共形比较。sample-pooled 对 batch-max。 | 同旧划分报覆盖、最差折覆盖和总宽。 | 已运行，保留历史方法对照。 [结果](PROJECT_STATUS.md#stage-0iv-进度) |
| EXP-X06 · P2 | 分组／动作资格敏感性。现行分组和单 Fill 参照，候选设计可另比较生产日分组或 Compression 增量；已知真值模拟可考察识别门槛。 | 指定唯一变化，记录组间差、支持与稳定性，模拟证据标注生成机制及外推限制。 | 相关历史诊断见[研究回顾](EVIDENCE_INDEX.md#e005)，新实验为候选，路径待冻结。 |
| EXP-X08 | 修正版 Physical 预算桥接。80／704 步×仅真／1× 完整伪监督，30 条连续轨迹。 | 固定及验证选中检查点、逐步损失、诊断窗、曝光、每 8 步验证、配对交互及最差区间。 | 已运行并核验，120 个检查点独立回放、十个配对对照复算。已查看外测上的探索。 [报告](reports/exp-x08-x09-budget-inputs.md) |
| EXP-X09 | RF 工艺信息消融。Press、Blender＋Press、全阶段、Feeder＋Blender。 | 同原队列、fit／test、窗口、时点及 RF 参数。验证全阶段参照后复用，报区间与样本 MAE、R²、区间和折配对。 | 15 个消融模型已运行并核验，全阶段五折回放一致；复算六个配对对照。已查看外测上的增量预测诊断。 [D09](RESEARCH_DECISIONS.md) · [报告](reports/exp-x08-x09-budget-inputs.md) |
| EXP-X10 | 真实标签密度学习曲线。25%／50%／100% 仅真 RF、修正版 Physical、Flat MLP。Physical 的 25% 与 100% 完整 1× 伪监督端点。 | 冻结三套标签子样本及原外折。统一每步 32 真样本、704 步及每 8 步验证，保留四类检查点。同候选池，低比例 Teacher 只用对应可见标签。按区间配对并报告逐折、逐标签种子及曝光。 | 已运行并核验。270 条神经轨迹，30 个新 RF、5 个复用 RF。独立回放 270 个固定 704 步检查点并复算三个端点对照。仅作已查看外测上的探索。长预算 H2 对照见 EXP-X11。 [D10](RESEARCH_DECISIONS.md) · [报告](reports/exp-x10-label-density.md) |
| EXP-X11 | 长训练预算下的 H2 最终结构对照。全量标签与完整 1× 伪监督，按 X10 训练规则。 | Physical 与树基线验收后复用。五个 Random-group、Flat、Single-stream 共 105 条新轨迹。四类检查点，固定 704 为主。另复用 X10 产物回溯检查点和密度交互。 | 已运行并核验 420 个新检查点，含逐样本指标、48 个配对对照、曲线和曝光。两种长预算口径的主对照方向一致。仅作已查看外测上的探索。 [D11](RESEARCH_DECISIONS.md) · [综合证据、图表与 EXP-03P 前置](reports/exp-x11-structure.md) |

## Stage I 停止与 EXP-03P 入口

**D13 Stage III 衔接。** 已运行并核验两个固定 704 代理各自的 Calibration 残差、U0/U1 四格及同库名义／稳健比较。候选可达性历史审计见原报告。活动资格、Hold／Abstain 及移动包络另由 D14 独立评估。 [Physical 共形校准与候选失效诊断](EVIDENCE_INDEX.md#e062)

**Stage I–II 桥接（D13，已运行并核验）。** 沿用 D12 时间和角色，固定 704 更新下两臂配对，附 Validation 选中快照与复用 Fit Teacher 预测基线。五代理已完成同候选优化与交叉评分。Physical-Bootstrap 的观察动作 Calibration 预测已封存，后续使用其独立残差重算 U0/U1，可并列 Real 配对。 [结构代理桥接实验结果与核验报告](reports/d13-structure-bridge.md)

Stage I 在 EXP-X11 收尾。D12 五折联跑已核验，继续按同源探索登记；U2/U3 方案与 Stage IV 依赖另议。 [五折联跑实验结果与核验报告](reports/d12-five-fold.md) · [联跑入口](EVIDENCE_INDEX.md#e066) · [汇总入口](EVIDENCE_INDEX.md#e067)

## D14 Press 针对性敏感性

| 实验 | 对照及数据角色 | 验收与证据 |
|---|---|---|
| EXP-X12 | G0–G3 独立资格和候选敏感性。前桶活动为主，14 分钟全活动为补充，q95/q99 均评估。复用 D13 两个 Physical 及各自 U0/U1 原阈值，D12 RF/HGB 为名义对照。 | 核验 Press 记录时钟、角色、模型回放、G0 候选键、Fit-only 来源、经验包络及 393/370/299 身份。分开记录推荐、假设 Hold、弃权。 |
| EXP-X13 | A0 原 State-only，A1 加前桶活动，A2 再加观察 Fill；五外折、三种子、相同 RF/HGB 配置。仅用 Fit 真值训练 60 个 A1/A2 模型。 | 独立回放 A0/A1/A2，外测评分前封存预测。报告 A2−A1 配对差、四个分层和逐折逐区间结果。 |

两项均已运行并核验，五折合计 70,740 条策略记录及 2,358 条消融外测预测。A0 原树和 60 个新树均经独立回放。使用已查看外测，按同源探索登记。 [冻结协议](EVIDENCE_INDEX.md#e081) · [结果与核验报告](reports/d14-press-eligibility.md) · [复现入口](EVIDENCE_INDEX.md#e085)

## 维护规则

新增实验前确定编号、研究问题、唯一变化、对照、数据角色、指标、验收、依赖和结果路径。对已经查看的外测做衍生比较时标探索。运行后登记配置、日志、逐样本明细及状态，结果数值集中在 [PROJECT_STATUS.md](PROJECT_STATUS.md)。以编号连接 [RESEARCH_DECISIONS.md](RESEARCH_DECISIONS.md) 和 [THESIS_STATUS.md](THESIS_STATUS.md)。保留未达门槛、未完成与证据缺失的原记录。
