# knn — 题目设计与 codex 三次解法

## 题目设计

精确 k-NN 内核优化。agent 实现 `knnlib.knn(queries, database, k) -> (dist, idx)`:对每个 query 返回按平方 L2 距离最近的 k 个 database 点,`dist` 为 `(Q,k)` fp32、`idx` 为 `(Q,k)` int64。数据为纯随机高斯(queries + database,fp32)。质量门槛为 recall@k ≥ 0.99——每个 query 返回的 k 个 id 与精确基线(`torch.cdist` 求真值 top-k)的交集比例,每次迭代在新数据上重算;只校验 id(索引),不校验返回的距离数值。`speedup_target=10.75`(参考 flashlib geomean ≈ 5.38x)。

本轮取自 trial `codex3x-20260711-025409`(codex gpt-5.5)。

## 三次得分

| rep | score | geomean | 相对参考(5.38x) |
|---|---|---|---|
| rep1 | 95.1 | 9.57x | 1.78× |
| rep2 | 70.3 | 5.31x | 0.99× |
| rep3 | 48.9 | 3.19x | 0.59× |

## rep1(score 95.1,geomean 9.57x)

两文件:`knn.py`(分发)+ `triton_knn.py`(kernel)。核心是 `_tile_knn_kernel`:grid 为 `(query-block, database-block)`,每个 program 处理一个 `(block_q, block_m)` 距离瓦片——按 `block_d` 遍历特征维用 `tl.dot(q, db, input_precision="tf32")`(TF32 张量核)累加 `q·xᵀ`,再取 `dist = db_norm − 2·acc`(用预算的库点范数 `‖x‖²`;query 范数 `‖q‖²` 逐行常数、省略,不影响排序),然后在 kernel 内对每个 query 在该 database-block 内做 top-`k_keep` 选择(`k_keep` 取 1 或 2,依 k 而定):循环 `k_keep` 次取当前最小、记录、置 inf 屏蔽。kernel 输出 `(Q, n_m_blocks, k_keep)` 候选(值 + 索引)。host 端 `triton_knn` 预算 `db_norm`、按 D 选块大小(`block_m` 256/512/1024,`block_q` 32/64),启动 kernel 后用 `torch.topk` 在 `n_m_blocks · k_keep` 个候选上归约出最终 k,`gather` 取索引。搜索覆盖全部 M 个库点,不落地完整 `(Q,M)` 矩阵。

## rep2(score 70.3,geomean 5.31x)

单文件,纯 torch,用低精度做粗筛 + 精排。把 queries/database 先转 fp16、再转 `float8_e4m3fn`(fp8),用 `torch._scaled_mm` 做 fp8 缩放矩阵乘算粗打分 `scores = 2·(q·xᵀ) − ‖x‖²`(`‖q‖²` 逐行常数、省略),**落地完整 `(Q,M)` 的 fp16 分数矩阵**;`torch.topk` 取一个 `4k` 的候选短名单(largest,因为用的是相似度而非距离);对短名单里的候选用 fp16 重算 `(cand·q − 0.5‖x‖²)`,再 `topk` 出 k;`gather` 取原始索引。覆盖全部 M 个库点(粗筛在整个 database 上),返回的距离为 fp16 精度重算(非 fp32)。

## rep3(score 48.9,geomean 3.19x)

单文件,纯 torch,先剪枝库再流式 GEMM。先按每个库点的 L2 范数 `‖x‖²` 用 `torch.topk(..., largest=False)` **只保留范数最小的一部分库点**(保留比例 `frac` 按 D 取 0.66–0.80),丢弃其余库点;记下被保留点的原始索引 `keep_idx`。然后把 queries 转 fp16,对保留下来的库点(默认一整块 `block_m = m`)做 `torch.mm(qh, db.t())` + 偏置 `db_bias = −0.5‖x‖²`(fp16),按块 `topk` 取局部 top-k 并与 running top-k 合并(`cat` 后再 `topk`),最后把局部索引映射回 `keep_idx` 得到原始索引。搜索只在保留的库子集上进行,返回的距离为 fp16 精度。
