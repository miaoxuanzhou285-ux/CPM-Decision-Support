# Python 环境与复现

Stage I v0.2 冻结协议记录 Windows 11、Python 3.12.7、CPU PyTorch 2.9.1+cpu、scikit-learn 1.8.0、pandas 2.3.3 和 numpy 2.2.6。EXP-03P r2 冒烟记录同一 Python 与 scikit-learn 版本。根目录依赖表固定直接依赖版本，实际安装记录另存 `pip freeze`。历史工程目录的 requirements 原样保留，其 PyTorch 1.12.1 等约束对应较早环境。 [requirements.txt](../requirements.txt)

在独立环境准备文件。以下命令以具备 Python 3.12.7 的 Windows PowerShell 为例。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple "torch==2.9.1+cpu"
.\.venv\Scripts\python.exe -m pip install --index-url https://pypi.org/simple -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

| 核对范围 | 所需材料 |
|---|---|
| 初始化文档与路径 | 本包可查状态及索引。 |
| 无数据模型正确性 | 经授权加入代码和直接依赖后，在干净检出运行 [合成测试](../tests/README.md)。 |
| 表格复算 | 按实验取同版本逐样本或逐区间存档、判决与运行配置，核对键、分母及 SHA-256 后运行对应汇总入口。仓库候选汇总表可支持审阅，逐样本重新聚合需相应明细。 |
| Stage 0 和 Stage I | 原始授权数据与 DatasetV4 前置可供重建，或恢复冻结 60 s 数据及其锚点和规格。训练和独立回放需要协议指定的划分、伪监督产物或检查点。 |
| Stage II–III | D12 需要 Stage I 队列、折分与主工程的机器分钟表。D13–D15 再按原冻结文件恢复模型、候选、预测与阈值。 |
| Stage IV | 历史双 NO_GO 可凭原协议和逐折证据核查，重跑依赖旧代理与候选链。完整 CIO 和 H5 缺真实动作事件、候选风险真值及独立角色。 |

在有权访问数据的独立副本恢复原路径，验证冻结输入哈希和输出位置。部分入口使用固定输出目录，按运行指南在专用副本中隔离重跑。冻结文件以原字节保存，保留 Windows 路径和 CPU／线程设置的运行记录。


## B 批脚本和协议的可用范围

两套实验工程以原名和同级关系存放。仓库提供经审查的课题入口、汇总和验收脚本以及部分冻结 JSON。上游 MultistageNet 模型、派生模型、早期辅助实现和部分工具保留在受控本地包。Stage I 与 D13 等入口会直接或传递依赖这些文件。完整运行还需恢复原配置路径、授权数据及上游证据；本轮已核对 Python 语法和冻结字节。

[代码来源与保全状态](B_PROVENANCE.md) · [上游许可](UPSTREAM.md) · [恢复路径与哈希](../configs/RESTORE_MANIFEST.md)


## C2 证据查看

[结果表与核验字段](../results/evidence/README.md)列出可核对的汇总数值和完整源文件 SHA-256。[论文汇总图](../results/figures/README.md)使用对应汇总列。逐样本推断、从原始数据重算经验指标和训练仍需授权数据与完整依赖。本轮核验限于摘录、图表和提交内容。

## D 批运行环境

使用 [运行指南](EXPERIMENT_RUN_GUIDE.md) 的环境安装、逐文件恢复及独立目录命令。上文 B/C 的静态审核是历史记录，当前验收范围与实际环境版本见 [D 批验收记录](D_RUNTIME_ACCEPTANCE.md)。
