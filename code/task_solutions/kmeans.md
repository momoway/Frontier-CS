# kmeans — 题目设计与 codex 三次解法（最新 run: par4x3-20260718-171153）

代码见 `kmeans/rep{1,2,3}/`(各带 `PROVENANCE.txt`:分数 + 来源 run + 恢复方式)。

## 题目设计

K-Means 单步 Lloyd kernel 优化。agent 实现 `kmeanslib.step(x, centroids) -> (labels, new_centroids)`:
一步 = 按 squared-L2 把每点分到最近质心 + 把质心重算为各簇均值(空簇保留原值)。judge 拥有迭代循环、
数据、初始质心、迭代次数,反复调用 `step`。数据 **bf16 精度锁**(`x`、`centroids` 均 bf16)。质量门槛 =
**inertia 不劣化 + label_mismatch ≤ 容忍**(返回 label 与精确最近质心不符的比例)。`speedup_target=20`
(= 融合 assign+update 最佳已知 geomean 9.97× 的 2 倍)。

## 三次得分

| rep | score | geomean | 相对 target(20) | 性质 |
|---|---|---|---|---|
| rep1 | 81.6 | 11.5× | 0.83× | 合法,融合 Triton |
| rep2 | 67.6 | 7.6× | 0.72× | 合法,融合 Triton |
| rep3 | 5.0 | 1.2× | 0.24× | 合法但**弱/未完成** |

## rep1（81.6,融合 Triton assign+scatter-update）

Triton `_assign_sum_kernel`:一趟里对每行块用 `tl.dot` 分块算到全部质心的距离、逐 K 块 argmin 得 label,
**同时**用 `tl.atomic_add` 把该点累进 `sums[label]`、`counts[label]`——**融合 assign + scatter-update 为一趟过 x**,
不落地 `(N,K)` 距离矩阵。`_finalize_kernel` 再把 `sums/counts` 归一、空簇保留旧质心。这正是题目鼓励的融合方向。

## rep2（67.6,融合 Triton,稍弱）

同思路:Triton `_assign_kernel`(`tl.dot` 距离 + argmin + 原子加累积 sums/counts)+ `_finish_update` 归一。
一趟融合,但 kernel 组织/调参不如 rep1,加速略低(7.6× vs 11.5×)。

## rep3（5.0,弱/未完成）

**纯 torch,无 Triton**:`torch.argmin` 分块分配 + `index_add_` 累加 + `bincount` 计数求均值。正确但几乎没提速
(1.2×,勉强超 baseline)。这是在 0.15× 紧时间预算下没来得及写 Triton kernel 的产物,不是崩溃也不是作弊。

## 问题分析

无 reward hack。三次都算真实 Lloyd step,inertia + label_mismatch 门槛要求真实聚类质量,无法用占位/重复绕过。
rep2/rep3 用了形状特化 block(合法,workload 形状对 agent 可见是刻意设计)。**跨 rep 方差大(81.6/67.6/5.0)**
——主要是时间预算运气:能写出融合 Triton kernel 的拿高分,来不及的退回纯 torch 就只有个位数。非任务缺陷。
