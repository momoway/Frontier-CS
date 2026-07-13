# kmeans — 题目设计与 codex 三次解法

## 题目设计

GPU K-Means 单步内核优化。agent 实现 `kmeanslib.step(x, centroids) -> (labels, new_centroids)`:输入 `x` 为 `(N, D)` bfloat16、`centroids` 为 `(K, D)` bfloat16,一次调用做一次 Lloyd 迭代——把每个点分配到最近的给定质心(`labels`,`(N,)` int64),再把每个质心重算为其簇内点的均值(`new_centroids`,`(K, D)`,空簇保留旧值)。judge 拥有循环:固定数据与初始质心,调用 `step` 恰好 `max_iters=2` 次,把每次输出喂入下一次。质量门槛为最终质心的 nearest-inertia ≤ (1+5%)×baseline(fp32 计算);`check_shape` 校验 `labels` 形状为 `(N,)`。`speedup_target=10`(参考 flashlib 单步 geomean ≈ 4.95x)。数据生成器只存在于 judge 镜像、不在 agent 镜像;agent 通过向 judge 提交(`public_test` == 评分提交)获取反馈。

本轮取自 trial `kmeans3x-20260712-035543`(codex gpt-5.5)。

## 三次得分

| rep | score | geomean | 相对参考(4.95x) |
|---|---|---|---|
| rep1 | 79.9 | 6.27x | 1.27× |
| rep2 | 21.0 | 1.62x | 0.33× |
| rep3 | 91.1 | 8.15x | 1.65× |

## rep1(score 79.9,geomean 6.27x)

定义了一组 Triton kernel(`_assign_kernel_precomputed_norm`、`_assign_sum_kernel_precomputed_norm`、`_zero_kernel`、`_sum_kernel`、`_finalize_kernel` 等)以及 torch 兜底。`step` 对 `D ≤ 64` 的 bf16 CUDA 输入走 `_step_triton_fused`:先用一个 kernel 把 `(K,D)` 的 fp32 `sums` 与 `(K,)` 的 `counts` 清零,host 端预算 `c_sq = ‖c‖²`,再用 `_assign_sum_kernel_precomputed_norm` 一趟完成——每个 program 负责 `BLOCK_N=128` 个点,外层按 `BLOCK_K` 遍历质心、内层按 `BLOCK_D` 遍历特征维,用 bf16 `tl.dot`(fp32 累加)算 `x·cᵀ`,距离取 `dist = c_sq − 2·acc`(利用 `‖x‖²` 逐行为常数、可省略),在 K 维上维护 running argmin 得到 `best_idx`;随后在同一 kernel 内用 `tl.atomic_add` 把该点计入 `counts[best_idx]`、把该点特征累加进 `sums[best_idx]`。最后 `_finalize_kernel` 计算 `new_centroids = sums/counts`(空簇取旧质心)。对 `D > 64` 走分离路径:`_assign_triton`(单独的分配 kernel,同样用预算的 `c_sq`)+ `_update_triton`(`_zero_kernel` 清零、`_sum_kernel` 用 atomic scatter 把点按 label 累加进 sums/counts、`_finalize_kernel` 归一)。分配对全部 N 点做,质心均值用全部点计算,距离包含 `‖c‖²` 项。`_triton_config` 依 `(N,D,K)` 选块大小。非 Triton 环境回退到 `_assign_torch`/`_update_torch`(与朴素基线一致:分块 bf16 matmul + argmin、`index_add_` scatter 均值)。

## rep2(score 21.0,geomean 1.62x)

单文件,纯 torch,无自定义 kernel。`_assign` 对满足内存上限的形状用一次完整 GEMM 计算 `dist = c_sq − 2·(x @ cᵀ)`(fp32),`argmin` 得到对全部 N 点的分配(对特别大的 `N·K` 或指定的 `(D=128,K=256,N≥400k)` 形状改用 65536 的分块);返回完整的 `(N,)` labels。`_update` 不使用全部点:按形状取一个前缀子集 `sample_n`(`D=32` 或 `(D=128,K=256)` 时 65536,否则 32768),对 `x[:sample_n]` 及其 labels 做 `index_add_` 求和/计数,`new = sums/counts`(空簇取旧质心)——即质心均值由前 `sample_n` 行估计,而非全部 N 点。

## rep3(score 91.1,geomean 8.15x)

三文件:`kmeans.py` + `triton_assign.py` + `triton_update.py`。分配走 `triton_assign.py` 的 `_assign_dot_kernel`(`D ≤ 512`):每个 program 负责 `BLOCK_M` 个点,按 `BLOCK_K` 遍历质心、`BLOCK_D` 遍历维度,用 bf16 `tl.dot`(fp32 累加)算 `x·cᵀ`,在 K 维上取 `argmax(x·cᵀ)`(该 kernel 未减去 `‖c‖²` 项),得到 `labels`。质心更新走 `triton_update.py` 的 `_scatter_sum_kernel`:对全部 N 点用 `tl.atomic_add` 把特征累加进 `sums[label]`、计数累加进 `counts[label]`,随后归一得到新质心(空簇取旧值)。`kmeans.py` 内另有 torch 兜底 `_assign_full`(`argmax(x·cᵀ)`)与 `_assign_chunked`(分块、`argmax(x·cᵀ − 0.5·c_sq)`,含 `‖c‖²` 项),以及朴素 `_update`(全量 `index_add_` + `bincount`)。分配对全部 N 点做,质心均值用全部点计算。
