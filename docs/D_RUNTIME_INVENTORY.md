# D 批运行材料清单

## GitHub 交付版本

完整压缩包 `cpm-runtime-overlay-20261210.zip` 为 **836,030,765 字节**，解压为 3,581 个文件、1,515,177,019 字节。ZIP 含原样的三份清单和 3,578 个去重对象。恢复后的 4,000 条路径包含 44 个 Git 文件以及 3,956 个受控恢复路径。

ZIP SHA-256 为 `3537aa688daa4ec4ff01366e6892a134d469260bdbec0ef9b8d4b03a8a05862e`，内部 `manifest.json` SHA-256 为 `6b02cc752b6866917fdd69435eb9e56fb2a1cead7ac583d6c5383625763b1625`。GitHub 侧已核对 16 个分卷与一份校验清单的大小和 SHA-256。 [私有 Release](https://github.com/miaoxuanzhou285-ux/CPM-Decision-Support-runtime/releases/tag/d-runtime-20261210)

| 内容格式 | 恢复路径数 | 逻辑字节 | 最大文件字节 |
|---|---:|---:|---:|
| Python | 83 | 1,139,292 | 46,819 |
| PowerShell | 1 | 1,329 | 1,329 |
| JSON | 370 | 6,102,614 | 112,951 |
| CSV | 1,401 | 954,652,942 | 94,387,916 |
| TSV | 1 | 9,507 | 9,507 |
| Excel | 8 | 385,406 | 77,586 |
| PT | 1,899 | 830,607,439 | 492,976 |
| Joblib | 50 | 83,246,982 | 2,634,675 |
| NPY | 60 | 8,117,760 | 180,352 |
| Markdown | 8 | 36,134 | 6,341 |
| LOG | 81 | 210,051 | 17,266 |
| TXT | 5 | 49,985 | 49,648 |
| PDF | 2 | 3,236,157 | 2,871,024 |
| PNG | 31 | 3,178,853 | 311,388 |

大于 1 MB 的有 105 条恢复路径、96 个去重对象。大于 10 MB 的有 18 条路径、14 个对象。大于 50 MB 的有 5 条路径、3 个对象，无单项大于 100 MB。同样按 GitHub 使用的 50/100 MiB 阈值统计，数量仍为 5/0 条路径和 3/0 个对象。ZIP 已压缩原包约 45%，ZIP 本身超过普通 Git 的单文件限制。

| 交付方式 | 评估 |
|---|---|
| 普通 Git | 适合公开的代码、配置和说明。逐文件存放会把大型二进制、原始数据和历史产物写入仓库历史，部分条目超过 50 MiB 警告阈值。836 MB 的 ZIP 超过 100 MiB 单文件上限。 |
| Git LFS | 技术上可存受控 ZIP，但下载端需要 Git LFS、私有仓库认证与可用带宽额度。Git 克隆需要额外核查实际对象是否到位。 |
| GitHub 私有 Release | ZIP 低于 Release 单资产 2 GiB 限制。为缩短实际上传时间，使用 16 个分卷和一份校验清单。认证下载后验各分卷及合成 ZIP 的 SHA-256，再调用原恢复器。公开仓库仍用普通 Git。 |

[GitHub 普通 Git 限制](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github) · [Git LFS 计费和额度](https://docs.github.com/en/billing/concepts/product-billing/git-lfs) · [GitHub Release 资产限制](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)

## R/N 依赖核查

下表的阶段目录均为原路径，主工程数据位于 `MultistageNet-main 2` 下。R1 按已有冻结协议运行，R3 和 N1–N5 沿用方案草案身份。 [运行命令与具体字段](EXPERIMENT_RUN_GUIDE.md)

| 任务 | 已核对的输入 | 尚缺或限制 |
|---|---|---|
| R1 | EXP-00 原始机器/实验室记录与 V4 前置表，两工程 60 s 锚点和机器表，v0.2/X07/X10/X11 冻结配置及日志，D12–D15 预测、检查点与阈值，3A/3B 候选及权重。 | v0.2 原权重、3A/3B 候选生成时的旧代理原检查点和完整训练日志无已找到副本。v0.2 可用入口重新训练，历史资格可从冻结候选库复算。需复核固定目录和原协议的路径习惯。 |
| R3 | `machine_60s_no_rtd.csv`、`feature_spec_v5_60s.json`、`exp03p_entered_floor_v1_r2/fold_roles.csv`、D12 严格预动作特征与候选构造代码、Stage I `cohort_audit.csv`。 | 真值生成器、生成参数、种子、合成训练/验证数据和已知最优动作均待新协议和实现。 |
| N1 | X09 RF 消融、X10/X11 逐折预测与权重、D12 `candidate_diagnostics.csv`、D13 `full_replay/candidate_predictions_blind.csv`。 | 可读取原预测、分组和候选。新 RTD 扫描、遮挡归因和动作方向验证仍需方案与输出。 |
| N2 | X10 `label_subsets.csv`、D12/R3 输入、D13 代理与冻结候选。 | 真实候选响应、效应误差与 Oracle 后悔依赖 R3 生成物。 |
| N3 | D12 `robust_comparison.csv`，D13 区间和候选，D15 `thresholds.csv`、`choices_blind.csv`、`cross_scored_choices.csv`。 | 真实部分可复算现有模型条件量。新扫描配置与带真值的尾部后悔待定义。 |
| N4 | D14 `run_v2` 的 G2、历史 3A/3B 候选与权重、D15 区间。 | 新偏好参数、独立 regret 校准角色、合成专家与 CIO 证书待冻结。两项历史 NO_GO 仍按原协议。 |
| N5 | D15 `thresholds.csv`、`observation_intervals.csv`、`coverage_by_batch.csv` 及各折候选组件。 | 观察动作覆盖可复算。未实施候选的真值与覆盖率依赖 R3。 |

## D 批原始盘点

2026-12-10。逐文件恢复清单、源路径与 SHA-256 随本地 `runtime-overlay/manifest.json` 提供。该清单列出 4,000 个路径，其中 44 个文件由公开 Git 检出提供。受控目录使用 3,578 个去重对象，共 1,513,216,136 字节，另有清单与统计文件。完整恢复的已登记文件共 1,890,974,451 字节。

| 类别 | 恢复路径数 | 逻辑字节 | 主要内容 |
|---|---:|---:|---|
| 运行代码与说明 | 80 | 956,406 | 两套工程的分析入口、模型和依赖；旧 30 s 入口额外导入的一份 MMPNet 模型文件 |
| 原始数据和数据说明 | 22 | 484,434,217 | 机器、质量与 LOGBOOK 原件，同级和主工程读入路径 |
| 冻结派生数据 | 56 | 68,896,735 | DatasetV4 必要输入及原通用训练入口数据，DatasetV5 30 s 与 60 s；13 个 60 s 文件的两套工程字节一致 |
| 历史产物 | 3,842 | 1,336,687,093 | Stage 0 数据审计，Stage I v0.2、X07–X11、方案 B，D12–D15 及其前置，历史 3A/3B 候选、权重和判决；包含失败留档 |

按后缀统计，CSV 有 1,401 个，954,652,942 字节；PT 有 1,899 个，830,607,439 字节；Joblib 有 50 个，83,246,982 字节；NPY 有 60 个，8,117,760 字节。原始工作簿恢复为 8 条路径，PDF 数据说明 2 条路径。超过 50 MB 的共有 5 条路径、3 种内容：`LiW Feeders 1.csv`（94,387,916 字节，两处）、`LiW Feeders 2.csv`（80,989,406 字节，两处）、D15 `run_v2/choices_blind.csv`（63,820,776 字节）。最大的文件为 Feeder 1 原表；无文件超过 100 MB。

## 共享范围

- **Git。** 新增七个课题专用入口或核验脚本、恢复和接口检查脚本、两份原字节候选协议，以及本批运行说明。现有 C 批汇总证据继续通过普通 Git 管理。
- **受控包。** 原始数据、派生时序、LOGBOOK 细目、数据划分、逐测量预测、逐候选评分、检查点、日志、含本机记录的冻结协议及权属待确认的模型和工具。MMPNet 仅取旧 30 s 共形的实际导入文件。上游源码与项目派生文件按原字节保存，来源沿用 [B 批记录](B_PROVENANCE.md) 与 [上游许可说明](UPSTREAM.md)。
- **留在原工作区。** 虚拟环境、缓存、源码仓库元数据、无关工程与草稿、独立的 LiquidSugar 样例、未被核心调用链引用的 V4 清洗副产物、旧工程的大量外围模型和临时输出。历史纳入的失败与负结果按原证据目录保留。
- 依据逐文件清单补充精确 Git 排除路径。未启用 Git LFS，恢复依赖本地、经授权的受控包，Git 无需下载 LFS 对象。 [运行指南](EXPERIMENT_RUN_GUIDE.md)
