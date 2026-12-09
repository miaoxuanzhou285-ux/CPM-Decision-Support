# 核心代码布局

第一批代码候选按原路径放在仓库根目录下的两个同级工程 `MultistageNet-main 2/` 和 `MultistageNet-Stage1-TeacherBootstrap-share-20260827/`。Stage I 的 `analysis/`、`model/` 固定了旧版与时间轴修正版。主工程的 `analysis/` 有 60 秒数据构建、严格预动作、候选优化、共形校准及历史资格检验。两套工程文件存在不同版本，按实验调用链保留各自来源。配置和结果继续用原路径引用，`src/` 当前承担导航索引。代码真正迁入本目录前，需另作相对路径与调用兼容验收。

查阅 [B 批实际纳入范围及尚缺依赖](../docs/B_PROVENANCE.md)。
