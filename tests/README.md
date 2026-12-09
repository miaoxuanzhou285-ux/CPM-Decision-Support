# 验收入口

原项目的 `MultistageNet-Stage1-TeacherBootstrap-share-20260827/analysis/test_stage1_time_axis_model.py` 提供位置编码、样本置换、分块和前反向检查。代码加入后，在仓库根目录执行 Stage II Action Stage Student 无数据验收。

```powershell
python -B "MultistageNet-Stage1-TeacherBootstrap-share-20260827/analysis/test_stage1_time_axis_model.py" --stage-ii
```

合成验收以原脚本记录的形状、精度、单位与误差容限为准。默认模式同时读取原队列中第一折 Fit 窗口与角色文件，恢复授权数据后方可执行。Fit 窗口、角色互斥、输入哈希、检查点回放及逐批复算按各实验验收，外测真值不得参与调试或选择。尚需在获批材料的干净检出上验证入口与依赖。

查阅 [B 批实际纳入范围及尚缺依赖](../docs/B_PROVENANCE.md)。
