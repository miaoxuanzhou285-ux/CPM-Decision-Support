# 实验运行入口

路径以原工程为根。执行前参见 [复现步骤](../docs/REPRODUCIBILITY.md)。

| 实验 | 工程与入口 |
|---|---|
| Stage 0 | 主工程 `analysis/build_dataset_v5_60s.py`，调用 `build_dataset_v5.py` 的构建逻辑 |
| Stage I v0.2 | Stage I 工程 `analysis/run_stage1_entered_floor.py`，模式 prepare、smoke、fold、summarize，可指定 `--out` 与 `--fold` |
| X07–X11 | Stage I 工程 `analysis/run_stage1_exp_x07.py`、`run_stage1_x08_x09.py`、`run_stage1_label_density_x10.py`、`run_stage1_structure_x11.py` |
| D12 | 主工程 `analysis/run_exp03p_entered_floor.py` 冻结与冒烟，`run_stage23_d12.py` 的 train、replay、calibrate、test，`summarize_stage23_d12.py` 汇总 |
| D13 | Stage I 工程 `analysis/run_stage12_bridge.py` 跨工程调用，同工程 `summarize_stage12_bridge.py` 做 pretruth 与 evaluate，`verify_stage12_bridge.py` 复算，主工程 `analysis/run_physical_stage3_d13.py` 校准 |
| D14 | Stage I 工程 `analysis/run_press_eligibility_ablation.py` |
| D15 | 主工程 `analysis/run_stage3_u23.py` 的 freeze、smoke、build、calibrate 与 `evaluate_stage3_u23.py`，历史成功输出标签为 `run_v2` |
| Stage IV 历史 | 主工程 `analysis/evaluate_dataset_v5_60s_stage3_inverse_rationalization.py`、`evaluate_dataset_v5_60s_fill_change_event_io.py` |

多个入口默认使用原工程的 `save/analysis/` 子目录写结果，有些不接受任意输出目录。重跑前按各原报告核对命令及先后顺序。

查阅 [B 批实际纳入范围及尚缺依赖](../docs/B_PROVENANCE.md)。

## D 批检查入口

- `python scripts/restore_runtime.py <受控包> <独立检出>` 校验 SHA-256 并恢复原路径。加 `--verify-only` 核对已恢复内容。
- `python scripts/check_d12_runtime.py <独立检出> --fold 1` 验证 r2 状态接口、fit 候选邻域，以及 RF、HGB、Action Stage 一个已保存种子的预测。
- `python scripts/check_stageiv_3b_runtime.py "<独立检出>/MultistageNet-main 2"` 复算 3B 所有冻版权重及逐折评分。随机单纯形参照沿用历史种子和 500 次抽样，在每个分组批量计算并与原评分比较。

[环境与各阶段运行命令](../docs/EXPERIMENT_RUN_GUIDE.md)
