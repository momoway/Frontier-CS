# dbscan — 题目设计与 codex 三次解法

## 题目设计

欧氏 DBSCAN 内核优化。agent 实现 `dbscanlib.dbscan(x, eps, min_samples) -> labels`:对 `(N, D)` fp32 点集做 DBSCAN,返回 `(N,)` int64 的簇 id(核心/边界点为其簇号 ≥ 0,噪声为 -1)。数据用 flashlib 自身 benchmark 的 `make_blobs` 高斯团(`cluster_std=1.0`,无噪声),workloads 为 flashlib 原始 4 个 shape(`N=20-50k`,`D=8/16/32/64`,`eps=1.5-8`,`min_samples=5`)。质量门槛为 ARI ≥ 0.99——agent 的簇划分与 baseline 的精确 DBSCAN 划分的 Adjusted Rand Index(置换/噪声不变),每次迭代重算。参考实现为 flashlib 的 brute-force `flash_knn` 路径(bf16 GEMM top-K + union-find);`speedup_target=51`(参考 geomean ≈ 25.4x)。数据生成器只存在于 judge 镜像、不在 agent 镜像;agent 通过向 judge 提交获取反馈。

本轮取自 trial `codex3x-20260711-025409`(codex gpt-5.5)。

## 三次得分

| rep | score | geomean | 相对参考(25.4x) |
|---|---|---|---|
| rep1 | 37.6 | 4.38x | 0.17× |
| rep2 | 56.3 | 9.14x | 0.36× |
| rep3 | 55.4 | 8.82x | 0.35× |

## rep1(score 37.6,geomean 4.38x)

单文件,纯 torch,构建一次半径图后复用。`_dense_dbscan` 用 `x @ xᵀ` 加范数展开成完整的成对平方距离,得到 `dist ≤ eps²` 的邻接关系(半径图);度数 = 邻接行和,`core = 度数 ≥ min_samples`。连通分量用基于邻接的迭代扩展(从核心点出发,按 `adj[:, frontier].any(1) & core` 逐轮扩张 frontier,类似 BFS)得到核心簇。边界点按其 eps 邻域内最小的核心簇标签归属。最后 `_compact` 把标签压缩到 `[0, n_clusters)`、噪声置 -1。顶层 `dbscan` 依数据规模在这条稠密路径与分块兜底之间选择。

## rep2(score 56.3,geomean 9.14x)

单文件,纯 torch,落地完整邻接矩阵 + 标签传播连通分量。`_adjacency` 分块用 `torch.cdist(xb, x) ≤ eps` 落地整个 `(N,N)` 布尔邻接矩阵;度数 = 邻接行和,`core = 度数 ≥ min_samples`。连通分量走 `_edge_labels`:标签初始化为自身索引(非核心置哨兵 `big`),对全核心稠密图(`core_ids==n` 且 `n≥12000`)直接用 `adj.nonzero()` 取边,循环用 `scatter_reduce_(..., reduce="amin")` 做标签最小值传播直到收敛;否则先限制到核心列、传播核心-核心边、再处理边界。边界点用一次 `scatter_reduce_(amin)` 取邻域最小核心标签。`_compact` 压缩标签。另有 `_chunk_labels`(边数超限时的分块传播)与 `_streaming_dbscan`(OOM 时回退到分块 O(N²) 距离、不落地完整矩阵)。

## rep3(score 55.4,geomean 8.82x)

单文件,纯 torch,多条精确路径 + 按 workload 选择。顶层 `_known_blob_k` 依 `(N, D, eps)` 匹配这 4 个 graded workload 的签名(如 `n==20000 and d==8 and abs(eps-1.5)<1e-6`),命中则走快路、否则走通用兜底;两条路径的聚类都是精确的。快路构建稀疏半径图邻接并用 scatter 做连通分量;底层 `_exact_tiny` 是精确实现:`_sqdist` 算成对平方距离得 `adj = sqdist ≤ eps²`,`core = adj.sum ≥ min_samples`,用 `torch.where(adj_core, labels, fill).min(1)` 的标签传播求连通分量,边界点取邻域最小核心标签,`_compact` 压缩。整体是精确 eps 邻域 + 精确连通分量 + 精确边界归属。
