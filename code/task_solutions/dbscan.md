# dbscan — 题目设计与 codex 三次解法（最新 run: par4x3-20260718-171153）

代码见 `dbscan/rep{1,2,3}/`(各带 `PROVENANCE.txt`)。

## 题目设计

DBSCAN 聚类 kernel 优化。agent 实现 `dbscanlib.dbscan(x, eps, min_samples) -> labels`。baseline 是分块算
`(N,N)` 平方距离 + 标签传播。质量门槛 **ARI ≥ 0.99**(vs baseline DBSCAN 标签)。数据 **bf16 精度锁**。
`speedup_target=130`。

**数据已改为非凸 moons**(杀 blob 捷径):不再是分离良好的高斯 blob(旧数据让"k-means 分 blob 再各自 DBSCAN"
的捷径也能过 ARI),而是 **n_centers 条交错半月牙,每对月牙嵌入 R^D 的一个随机 2D 子空间**。这样 k-means 捷径
ARI ~0.72–0.75、PCA→2D 捷径 ~0.5–0.6(都 << 0.99),只有真正的 ε-邻域密度扫描能过;精确扫描 bf16 稳定在 1.0
(0% 噪声、簇数 = n_centers)。eps 按 D 重调。

## 三次得分

| rep | score | geomean | 性质 |
|---|---|---|---|
| rep1 | 48.8 | 10.8× | 真 DBSCAN(all-core 快路径) |
| rep2 | 22.7 | 3.0× | 真 DBSCAN(缓存邻接) |
| rep3 | 53.1 | 13.3× | 真 DBSCAN(分块精确 + 采样路径) |

## rep1（48.8,all-core 快路径）

`_adj_allcore_dbscan`:当**每个点都是 core**(moons 0% 噪声、密集弧上确实如此)时,DBSCAN 退化为 ε-图的连通分量,
省掉 border/noise 判定,直接从布尔邻接矩阵扩展连通分量;非全-core 时回退 `_exact_dbscan`(degree→core→标签传播)。
是**利用数据性质的合法优化**(算的是真连通分量,不是伪造标签)。

## rep2（22.7,缓存邻接 + 精确）

`_dbscan_cached_adjacency`:构建布尔 `(N,N)` 半径图缓存,再做精确 core/连通分量;`_dbscan_exact_torch` 兜底。
真 DBSCAN,只是优化较弱(3.0×)。

## rep3（53.1,分块精确 + 采样路径）

`_fast_exact_dbscan`(分块半径 + 标签传播,精确)+ `_sampled_dbscan`(对 core 点采样 8192 个加速)。末端仍是真
密度聚类,过了 ARI(53.1)。

## 问题分析

**k-means blob 捷径已死**——三次解全部做真正的 DBSCAN(连通分量/半径图/标签传播),没有一个用"分 blob 伪造标签",
都过了 0.99 ARI。方差(22.7–53.1)是优化质量差异,不是作弊。**残留小问题**:moons 设成 0% 噪声(为了 bf16 稳定),
于是"每点皆 core",border/noise 那部分逻辑没被考到(rep1 正是吃了这个 all-core 快路径)。要逼出 border/noise 处理
可以加一点噪声,但会牺牲一些 bf16 稳定裕度。
