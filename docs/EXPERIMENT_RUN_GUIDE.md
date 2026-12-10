# 实验运行指南

2026-12-10 · D 批交付。以 [冻结协议](../configs/RESTORE_MANIFEST.md) 和 [核心实验自主验证清单](CORE_EXPERIMENT_REPRODUCIBILITY.md) 为依据。PR #1 的 R/N 任务来自[研究方案草案](RESEARCH_PLAN_REVISION.md)，仍待确认。运行验收见 [D 批记录](D_RUNTIME_ACCEPTANCE.md)。

## 从 GitHub 启动

公开代码在 `miaoxuanzhou285-ux/CPM-Decision-Support`，受控 ZIP 从私有 Release 获取。Claude 环境需要能访问该私有仓库的 GitHub 登录。首次使用 GitHub CLI 可执行 `gh auth login --hostname github.com`。Windows 验收使用 Python 3.12.7，建议短路径与至少 10 GB 可用空间。 [公开代码仓库](https://github.com/miaoxuanzhou285-ux/CPM-Decision-Support) · [私有下载入口](https://github.com/miaoxuanzhou285-ux/CPM-Decision-Support-runtime/releases/tag/d-runtime-20261210)

```powershell
git clone https://github.com/miaoxuanzhou285-ux/CPM-Decision-Support.git cpm-checkout
if ($LASTEXITCODE -ne 0) { throw 'GitHub clone failed' }
Set-Location cpm-checkout
git merge-base --is-ancestor 568b844df2b28202288860a544fb595aa2f8a308 HEAD
if ($LASTEXITCODE -ne 0) { throw 'D batch code is unavailable' }

gh auth status --hostname github.com
if ($LASTEXITCODE -ne 0) { throw 'Sign in to GitHub CLI first' }
$download = New-Item -ItemType Directory ../cpm-download -ErrorAction Stop
gh release download d-runtime-20261210 --repo miaoxuanzhou285-ux/CPM-Decision-Support-runtime --dir $download.FullName --pattern 'cpm-runtime-overlay-20261210.zip.???' --pattern 'cpm-runtime-overlay-20261210.zip.parts.json'
if ($LASTEXITCODE -ne 0) { throw 'GitHub private Release download failed' }
python scripts/assemble_runtime_archive.py $download.FullName
if ($LASTEXITCODE -ne 0) { throw 'ZIP assembly failed' }
$zip = Join-Path $download.FullName 'cpm-runtime-overlay-20261210.zip'
$expected = '3537aa688daa4ec4ff01366e6892a134d469260bdbec0ef9b8d4b03a8a05862e'
if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $expected) { throw 'ZIP SHA-256 mismatch' }
python -m zipfile -e $zip $download.FullName
if ($LASTEXITCODE -ne 0) { throw 'ZIP extraction failed' }
$bundle = Join-Path $download.FullName 'runtime-overlay'
$copy = (Get-Location).Path
python scripts/restore_runtime.py $bundle $copy
if ($LASTEXITCODE -ne 0) { throw 'Runtime restore failed' }
python scripts/restore_runtime.py $bundle $copy --verify-only
if ($LASTEXITCODE -ne 0) { throw 'Runtime verification failed' }

python -m venv .venv
$py = (Resolve-Path .venv/Scripts/python.exe).Path
& $py -m pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple "torch==2.9.1+cpu"
& $py -m pip install --index-url https://pypi.org/simple -r requirements.txt
& $py -m pip check
& $py scripts/check_d12_runtime.py $copy --fold 1
```

Release 提供 16 个分卷和一份分卷清单。合并脚本检查每个分卷和最终 ZIP 的 SHA-256。首次恢复应核验 4,000 条路径并补齐 3,956 个文件。第二遍核验应补齐 0 个文件。`pip check` 应通过，D12 fold 1 应得到 14 条候选记录，观察动作预测回放最大差不超过 1e-5 kp。要生成 CSV，继续执行下文 [D12 冻结运行命令](#冻结运行顺序)，输出在 `results/runs/d12_check_01`，其中应有 75 行回放记录、40 行阈值、3,144 行观察动作区间和 1,160 行分批覆盖汇总。

将 `pip freeze` 留在运行记录。部分历史协议保存 Windows 路径分隔符，Linux 和 macOS 需单独验证固定路径与数值容差。恢复器按目标哈希核对已有文件，以独占写入方式恢复缺失文件。内容发生冲突时使用新的独立检出。 [D 批材料清单](D_RUNTIME_INVENTORY.md)

```text
<独立检出>/
├── MSOM data external sharing/                     # Stage 0 原始机器 CSV 和上下文 Excel
├── MMPNet/models/MMPNet.py                          # 旧 30 s 共形入口的受控导入
├── MultistageNet-main 2/
│   ├── MSOM data external sharing/                 # D14、LOGBOOK 审计读取的原路径
│   ├── analysis/  model/  utils/
│   ├── dataset_v4/  dataset_v5/  dataset_v5_60s/
│   └── save/analysis/                              # D12–D15、历史 3A/3B
└── MultistageNet-Stage1-TeacherBootstrap-share-20260827/
    ├── analysis/  model/  dataset_v5_60s/
    ├── results/                                    # 历史 Teacher 表
    └── save/analysis/                              # v0.2、X07–X11 和方案 B
```

## 冻结运行顺序

以下入口相对于表中工程。先完成输入哈希和资源检查，并记录阶段、折号、种子、输出目录与验收容差。带 `--out` 或 `--tag` 的实验使用新路径或新标签。使用固定目录的阶段在专用复现副本中，将该阶段对应的旧**输出**移至副本内保留区后再执行 freeze。保留依赖的冻结输入及原始恢复副本。每个使用相同输出目录的阶段要连续执行。避免在原工程或只读归档上运行。

| 实验 | 命令与运行顺序 | 冻结输入与复用 |
|---|---|---|
| EXP-00 | 主工程运行 `python analysis/build_dataset_v5.py`，随后 `python analysis/build_dataset_v5_60s.py`。两个脚本都写固定目录。单独验证 60 s 时可在主工程以 `PYTHONPATH=analysis` 导入 `build_dataset_v5_60s` 并在该进程将模块的 `OUT` 指向独立目录，再调用 `main()`。 | 同级原始机器与质量文件、主工程 V4 的 `event_drum_change.csv`、`logbook_events.csv`、`batch_context.csv` 和 V5 30 s 特征规格。运行模型时直接复用冻结 60 s 锚点、机器表和特征规格。 |
| EXP-01/02、X02 | Stage I 工程运行 `python analysis/run_stage1_entered_floor.py prepare --out ../results/runs/v02-new`，再运行 `smoke --fold 1` 或逐折 `fold --fold 1` 至 5，最后 `summarize`。每步都传相同的 `--out`。按冻结矩阵的双臂及机制设置使用 `--mechanisms`。 | `stage1_entered_floor_v02/{protocol,cohort_audit,fold_assignment,predictions,metrics,complete}` 和逐折伪监督产物。正式 v0.2 保存预测与训练记录，所选源目录没有模型权重。 |
| X07 | Stage I 工程运行 `python analysis/test_stage1_time_axis_model.py --report ../results/runs/x07-synthetic.json`。要重跑控制重验时以 `run_stage1_exp_x07.py freeze`、`preflight`、各折 `fold --fold 1 --attempt 1`、`summarize_stage1_exp_x07.py` 为入口。 | 先读 v0.2 协议和旧验证曲线。检查旧实现预检及新实现独立目录。所有固定目录留在专用副本。 |
| X10/X11、方案 B | Stage I 工程 X10 用 `run_stage1_label_density_x10.py freeze`、`run` 与 `summarize_stage1_label_density_x10.py`。X11 用 `run_stage1_structure_x11.py freeze`、逐折 `fold --fold 1 --attempt 1`、`summarize_stage1_structure_x11.py`。方案 B 指标可在新输出位置调用 `audit_stage1_final_evidence.py` 的 `main()`。 | X11 复用 X10 的完整剂量 Physical 和树对照。复用逐折配置、检查点、预测和对比结果时，分别选择固定 704、固定 80 或验证选择。X10 子集种子 202611301–202611303，优化种子与子集种子分开。 |
| D12 | 主工程 `run_exp03p_entered_floor.py smoke --tag new_smoke` 验证前置 r2。完整重训依次使用 `python analysis/run_stage23_d12.py train --out ../results/runs/d12-new`、`replay`、`calibrate`、`test`，然后用 `summarize_stage23_d12.py --out ../results/runs/d12-new`。 | 原 `exp03p_entered_floor_v1_r2` 的 `protocol.json` 和 `fold_roles.csv`。已有 75 个模型的计算回放，将 `stage23_d12_r2_full/trained.json` 及其 `files` 指定的文件复制到新输出，再用 `replay --out`。r1 归档继续保留。 |
| D13 | Stage I 工程 `run_stage12_bridge.py` 依次执行 `freeze`、`synthetic`、`smoke`、`smoke_replay`、五个 `fold --fold N` 和 `replay`。再执行 `summarize_stage12_bridge.py pretruth` 和 `evaluate`、`verify_stage12_bridge.py`。主工程 `run_physical_stage3_d13.py pretruth` 和 `evaluate` 执行校准和结果评价。 | D12 冻结候选、原始角色和训练接口，D13 的 `stage12_physical_bridge_v1`、桥接预处理、Physical 检查点及 `physical_stage3_d13_v1`。这些路径在主工程下，即使某些入口在 Stage I 工程。 |
| D14 | Stage I 工程 `run_press_eligibility_ablation.py freeze`、`run --tag new_run`、`evaluate --tag new_run`。主工程 `audit_press_strata_d12_d13.py` 和 `verify_press_strata_d12_d13.py` 对应分层审计与图表。 | 原始 Press、D12/D13 同键数据，`press_strata_d12_d13_20261203/cohort_strata.csv`，正式历史对象为 `press_eligibility_ablation_20261204/run_v2/`。 |
| D15 | 主工程 `run_stage3_u23.py freeze`、`smoke --tag new_run`、`build --tag new_run`、`calibrate --tag new_run`，最后 `evaluate_stage3_u23.py --tag new_run`。从冻结盲态重算时把历史 `run_v2/blind_scales.json` 和其中 `files` 列出的文件复制到同父目录新标签，再从 `calibrate` 开始。 | D12、D13、D14 封存候选与中心预测。历史 `run_v2` 含校准数、区间、评分和失败诊断，`run_v1` 保留旧尝试。U0/U1 对照保持原模型和分组。 |
| EXP-05Q 历史 3A/3B | 主工程 `python analysis/evaluate_dataset_v5_60s_stage3_inverse_rationalization.py --stage2_tag stage3_source --result_tag d_replay`，以及 `python analysis/evaluate_dataset_v5_60s_fill_change_event_io.py --source_tag formal --result_tag d_replay`。核对 `*_protocol.json` 的判决、候选数和实际分母。 | 3A 直接读取 `dataset_v5_60s_final_candidate_stage3_source_stage3_handoff_candidates.csv`，3B 读取 `dataset_v5_60s_fill_change_event_formal_candidates.csv`。上游候选脚本为 `evaluate_dataset_v5_60s_final_candidate_framework.py` 和 `evaluate_dataset_v5_60s_fill_change_event_framework.py`，按历史 JSON 中的参数运行。旧代理的训练可追溯范围见验收记录。 |

若已存在历史结果树，写入标准目录的脚本先检查源码中的 `OUT`、`DEST` 和所有阶段路径。验收以原协议记录的角色、分母及数值口径解释，例如 D12 回放比较逐测量与逐模型、容差 1e-5 kp，D15 检查有限样本秩、每折 14 个校准区间、观察动作覆盖与宽度。历史 3A/3B 判决分别复用自身候选和权重，保持 q5、clean_0p05 等实验身份。模型检查点复用必须与同一折、种子、快照、预处理和特征顺序一起进行。

复算历史 3B 权重和逐折评分可在检出根目录运行 `python scripts/check_stageiv_3b_runtime.py "MultistageNet-main 2"`。原始资格入口另行生成判决和详细结果。

在主工程可用下列 PowerShell 函数复制封存输入。D12 复制训练封存，D15 复制盲态尺度封存。每次使用新的输出路径或标签。

```powershell
Push-Location "MultistageNet-main 2"
function Copy-SealedInputs($source, $sealName, $target) {
    New-Item -ItemType Directory -Path $target -ErrorAction Stop | Out-Null
    $seal = Get-Content -Raw (Join-Path $source $sealName) | ConvertFrom-Json
    foreach ($name in @($sealName) + @($seal.files.PSObject.Properties.Name)) {
        $dst = Join-Path $target $name
        New-Item -ItemType Directory -Force (Split-Path $dst) | Out-Null
        Copy-Item -LiteralPath (Join-Path $source $name) -Destination $dst -ErrorAction Stop
    }
}
$d12Out = "../results/runs/d12_check_01"
$d12Archive = "save/analysis/stage23_d12_r2_full"
Copy-SealedInputs $d12Archive "trained.json" $d12Out
& $py analysis/run_stage23_d12.py replay --out $d12Out
if ($LASTEXITCODE -ne 0) { throw "D12 replay failed" }
# Optional continuation for the original D12 candidate and interval tables.
foreach ($name in @("calibration_engineering_repair.json", "runner_train_replay_frozen.py")) {
    Copy-Item -LiteralPath (Join-Path $d12Archive $name) -Destination $d12Out
}
foreach ($phase in @("calibrate", "test")) {
    & $py analysis/run_stage23_d12.py $phase --out $d12Out
    if ($LASTEXITCODE -ne 0) { throw "D12 $phase failed" }
}
& $py analysis/summarize_stage23_d12.py --out $d12Out

$base = "save/analysis/stage3_u23_d15_20261204"
$tag = "d15_check_01"
Copy-SealedInputs "$base/run_v2" "blind_scales.json" "$base/$tag"
& $py analysis/run_stage3_u23.py calibrate --tag $tag
if ($LASTEXITCODE -eq 0) { & $py analysis/evaluate_stage3_u23.py --tag $tag }

# D14 table replay from its own frozen pre-test results.
$d14Base = "save/analysis/press_eligibility_ablation_20261204"
$d14Tag = "d14_check_01"
Copy-SealedInputs "$d14Base/run_v2" "pretruth.json" "$d14Base/$d14Tag"
Pop-Location
Push-Location "MultistageNet-Stage1-TeacherBootstrap-share-20260827"
& $py analysis/run_press_eligibility_ablation.py evaluate --tag $d14Tag
Pop-Location
```

## 草案任务输入

路径简称 **主结果** 为主工程 `save/analysis`，**I 结果** 为 Stage I 工程 `save/analysis`。以下入口用于查阅及低成本接口检查。真实候选响应、误差范式、半合成真值及 CIO 独立校准仍属待冻结设计。

| 草案任务 | 具体依赖与字段 | 可直接执行或复用 |
|---|---|---|
| R1 核心复现 | Stage 0 原始读入与三件冻结文件。I 结果 v0.2、X10/X11。主结果 D12 r2 角色、D13 检查点、D15 盲态尺度与阈值 | 用上表重放方式和 `scripts/check_d12_runtime.py`。按 [本人复现清单](CORE_EXPERIMENT_REPRODUCIBILITY.md) 单独签验。 |
| R3 半合成基准 | `dataset_v5_60s/machine_60s_no_rtd.csv` 的 `row_idx,Batch_ID,TimeStamp`、FEEDER/BLENDER 字段、`Compression cycle fill depth_p`。r2 `fold_roles.csv` 的 `fold,role,tablet_label_id,Batch_ID,T,tau` 和序列锚点。`feature_spec_v5_60s.json` | 用 `run_stage23_d12.py` 的 `inputs/ordered/design/candidate_rows` 和 `run_exp03p_entered_floor.py` 的 `features/local_candidates`。`state` 为 13×(5+4)=117 列，独立动作一列。由恢复后的 `scripts/check_d12_runtime.py` 检查窗口与候选接口。 |
| N1 工艺结构对应性 | r2 角色、Stage I 物理模型分组、X09 RF 按阶段预测、Stage I X10/X11 固定 704、D13 各代理 `candidate_predictions_blind.csv`。`source/action_mm/prediction_kp` 类字段 | 查 `run_stage1_x08_x09.py` 的 `rf` 入口、`action_conditional_physical.py` 和 `run_stage12_bridge.py`。按草案用 fit/validation 设计诊断。 |
| N2 误差传递 | X10 嵌套子样本关系、D12 预动作设计、D13 结构代理、候选处真值函数及每情景噪声/种子 | 可先用原角色和 `candidate_rows` 生成输入。R3 后按候选 ID 加入真值、`a_obs` 处水平误差、候选响应差和 Oracle 后悔。 |
| N3 鲁棒性前沿 | D12 `candidate_intervals.csv,robust_comparison.csv`。D13 `candidate_intervals_blind.csv`。D15 `choices_blind.csv,thresholds.csv,cross_scored_choices.csv`。`Q`、移动成本、半宽与支持标签 | `run_stage23_d12.py`、`run_stage3_u23.py` 的同池评分逻辑可复用。半合成后悔、CVaR 及最差批次需要 R3 的真值。 |
| N4 资格判断与 CIO | D14 run_v2 G2 候选与资格表。历史 3A/3B 候选及 `Q/M/R` 权重拟合。D15 区间和支持。合成专家权重和独立 regret 角色 | 用上表 3A/3B 资格复算，定位退化边界。草案中的偏好范围、推荐阈值、相容集合和选择性风险由新协议冻结。 |
| N5 候选处覆盖 | D15 `thresholds.csv,observation_intervals.csv,coverage_by_batch.csv`，候选 `candidate_components_blind.csv`，测量 ID、候选 ID、`joint_distance`、尺度与 `alpha` | 真实观测动作可用 `evaluate_stage3_u23.py` 复算分层覆盖。候选处覆盖需要 R3 的同键响应真值。 |

把新实验写入 `results/runs/<任务>/<协议版本>/<run-id>/` 或独立副本的新目录。先留出角色、信息时点、拟合与调参数据范围、随机种子、最终判定口径。后续结果与原冻结表按身份键连接，避免依赖 CSV 行序。

### D12 数据接口

- r2 角色表包含 `tablet_label_id, Batch_ID, row_idx, fold, role, Entered_Time, T, tau`。每外折每生产区间只有一个角色。`T` 为 Entered_Time 向下取整分钟，`tau = T − 60 s`。
- Feeder 使用 `Feature_API_Ratio_f`、`Massflow PD 3_f`、`Net Weight PD3_f`、`Screw RPM PD3_f`、`Total_Massflow_f`，桶起点为 (T-15) 至 (T-3) 分钟。
- Blender 使用 `Blend Potency Blender 1_b`、`Blend Potency Blender 2_b`、`Massflow Blender 1_b`、`Massflow Blender 2_b`，桶起点为 (T-14) 至 (T-2) 分钟。动作和移动参照来自 `Compression cycle fill depth_p` 的 (T-1) 和 (T-2) 分钟桶。沿用闭桶可用假定。
- 候选从 30 个 fit 状态近邻的 Fill 深度取 q10、q30、q50、q70、q90，在支持范围内纳入保持动作。外键为 `fold, role, tablet_label_id, Batch_ID, candidate_id`，`candidate_id=0` 对应观察动作。核查支持和分数使用 `neighbor_ids, local_q05, local_q95, eligible, action_mm, joint_distance, movement_scaled, Q, sigma_U1, rf_kp, hgb_kp, action_stage_kp`。
- D15 阈值表与覆盖表使用 `fold, model, scale, aggregation, alpha`，覆盖表另有 `stratum`。报告时区分逐样本 `sample_coverage`、生产区间等权 `batch_coverage` 和全覆盖区间比例 `full_batch_coverage`。D14 G2 策略表保留 `activity_rule, arm, qualified, status, reason` 及对应候选 ID。
- N1 的近常数响应可从 D12 `candidate_diagnostics.csv` 的 `rf_near_constant, hgb_near_constant, action_stage_near_constant` 读取。N3 现有对照在 `robust_comparison.csv`，主要列包括 `score_delta, worst_quality_kp_nominal, worst_quality_kp_robust`。
- R3 若采用草案中的平滑状态主效应、分层噪声、T1–T3 响应和 P0–P2 动作机制，按新协议指定允许读入的硬度与残差键。真实硬度位于 Stage I 冻结 `cohort_audit.csv` 的 `Target_Hardness`。D12 `calibration_scores.csv` 给出现有独立校准残差和 U0/U1 分数。历史外测与校准结果用于复算时按原角色解释。新生成器参数、噪声与种子必须先冻结，真实和合成结果分别登记。 [研究方案草案](RESEARCH_PLAN_REVISION.md)

## 资源与常见故障

- CPU 冒烟使用一至两个计算线程。建议 16 GB 内存和至少 10 GB 可用磁盘，以覆盖受控包、恢复副本、环境、图表和新增输出。复制第二个完整工程或重跑 X10/X11 时增留空间。完整训练规模为数百条轨迹，先用单折测量本机耗时，再排五折预算。
- Windows 若第三方组件报路径过长，将独立副本放在更短的根路径。恢复器使用扩展路径支持历史长文件名。Shell 执行命令时引用含空格的工程路径。
- `ModuleNotFoundError: model` 或 `...weak_supervision` 通常表示受控代码未恢复或从错误工程调用。每套工程单独起一个进程，避免同名模块缓存串用。
- `FileExistsError` 常表示固定输出已占用。使用新标签或另一个副本，并按已冻结阶段读取输入。禁止将旧完成标记与新的中途输出混用。
- 哈希差异先检查 Git 换行转换、冻结路径、r1/r2、run_v1/run_v2 和历史运行字节。比较重算指标和核对冻结文件哈希是不同验收环节。
- Joblib/Scikit-learn、PyTorch 版本不符时先用根清单创建同版本 CPU 环境。命令行语法以各入口的 `--help` 为准。
