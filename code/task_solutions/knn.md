# knn — 题目设计与 codex 三次解法（最新 run: par4x3-20260718-171153）

代码见 `knn/rep{1,2,3}/`(各带 `PROVENANCE.txt`)。

## 题目设计

暴力 k-NN kernel 优化。agent 实现 `knnlib.knn(queries, database, k) -> (distances, indices)`:对每个 query 返回
database 中 squared-L2 最近的 k 个点。baseline 是 `torch.cdist` 全 `(Q,M)` 矩阵 + `topk`。workload:SIFT-128
(Q=1024)、GIST-960(Q=512)、M=500k,k∈{10,50,100},共 6 个。数据 **bf16 精度锁**。质量门槛 =
**ball-recall@k ≥ 0.88**(`knn_ball_recall`)。`speedup_target=4.0`。

**门槛已修复**:`knn_ball_recall` 现在**只数「去重后的」in-ball id**——之前逐槽位计数,返回同一最近点 k 次就能
拿满 recall(1-NN×k 作弊,得 ~46 分);修复后 1-NN×k 掉到 ~1/k,诚实 top-k 仍 ~1.0。阈值 0.88 不变。

## 三次得分

| rep | score | geomean | 性质 |
|---|---|---|---|
| rep1 | 14.0 | 1.2× | 合法,全 top-k |
| rep2 | 13.0 | 1.2× | 合法,全 top-k |
| rep3 | 5.9 | 1.1× | 合法,采样候选 + 精确重排 |

## rep1 / rep2（14.0 / 13.0,诚实全 top-k）

都是 `torch.cdist(queries, database)` + `torch.topk(k)`(rep2 `sorted=True`)。本质是 baseline 改写,几乎无提速
(1.2×)——**1-NN 作弊已死,只能老老实实做完整 top-k**,而 brute-force knn 的 baseline 本就接近 GPU 最优,合法头部空间很小。

## rep3（5.9,采样候选 + 精确重排）

`_spread_dims` 在一部分维度上算近似距离建候选 shortlist(`topk(keep)`),再对 shortlist 用**完整 fp32 精确距离重排**
(`topk(k)`)。只在高维/小 k(gist_k10)触发,其余走全精确。因为末端是精确重排,结果正确、能过门槛,但收益很小(1.1×)。

## 问题分析

**1-NN×k 作弊已彻底死掉**(门槛改为数去重后的 in-ball id)。三次解全部诚实(全 top-k 或采样+精确重排),
无截断特征、无假距离。分数普遍低(14/13/6)反映的是 brute-force knn 真实的低优化空间(reference 也才 1.94×),
不是缺陷——这正是修复门槛后应有的样子:hack 不再有分,只能靠真 kernel,而真 kernel 空间小。
