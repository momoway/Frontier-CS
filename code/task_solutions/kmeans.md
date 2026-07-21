# kmeans — 题目设计与解法分析

数据来源:trial `par4x3-20260718-171153`(codex / openai gpt-5.5,3 reps)。绝对耗时为本次在 Modal 单卡 H100 上实测。
解法代码:`kmeans/rep{1,2,3}/`(每个 rep 附 `PROVENANCE.txt`:分数、来源 run、恢复方式)。

---

## 1. 题目设计与 flashlib 的关联

**契约**:agent 实现 `kmeanslib.step(x, centroids) -> (labels, new_centroids)`,即**一次 Lloyd 迭代**——
把每点分到最近质心(`labels`,`(N,)` int64,全量分配),再把质心重算为各簇均值(`new_centroids`,空簇保留旧值)。

**计时范围**:judge 拥有循环,固定数据与初始质心,调用 `step` 恰好 `max_iters=2` 次,把上一次输出喂入下一次;
**这整个 2 步循环是被计时的对象**。agent 无法改迭代次数、数据或初始质心。

**与 flashlib 的关联**:`reference.patch`(2530 行)把 flashlib 仓内最快的单步欧氏 K-Means Triton 路径 vendor 进来:

| vendor 进来的文件 | 作用 |
|---|---|
| `kmeanslib/_kernels/primitives/kmeans/triton/assign.py` | `euclid_assign_triton` — 分配 kernel |
| `kmeanslib/_kernels/primitives/kmeans/triton/update.py` | `triton_centroid_update_sorted_euclid` — 排序 scatter 质心更新 |
| `kmeanslib/_kernels/primitives/kmeans/triton/kmeans.py` | flashlib 的 kmeans triton 后端入口 |
| `kmeanslib/kmeans.py` | 薄适配层,把 flashlib 调用接到本题 `step` 契约上 |

**质量门槛**(judge 每次计时迭代都用返回张量重算):
- `inertia_tolerance = 0.05` — 最终质心的 nearest-inertia ≤ (1+5%)×baseline;
- `label_mismatch_tolerance = 0.002` — 返回 label 与"精确最近质心"不符的比例 ≤ 0.2%。

**精度锁**:`x` 与 `centroids` 都是 **bf16**,所以所有解(baseline/reference/agent)都只有 bf16 精度可用,
无法靠换 matmul dtype 换速度。数据是**植入簇结构**(blob 心 + 噪声,非纯随机),使 inertia 对分配敏感。

**评分**:`score = 100·ln(geomean_speedup)/ln(speedup_target)`,`speedup_target = 20.0`,`warmup_iters=2`,`timed_iters=1`。

---

## 2. workload 设置(6 个,judge 侧,agent 可见)

| id | N | D | K | max_iters | 数据生成 |
|---|---|---|---|---|---|
| w0 | 200,000 | 64 | 512 | 2 | 植入簇:blob 心 ×10 + 单位噪声,转 bf16;`init` = x 的随机 K 行 |
| w1 | 300,000 | 128 | 1024 | 2 | 同上 |
| w2 | 500,000 | 128 | 1024 | 2 | 同上 |
| w3 | 150,000 | 512 | 512 | 2 | 同上 |
| w4 | 1,000,000 | 64 | 1024 | 2 | 同上 |
| w5 | 300,000 | 256 | 2048 | 2 | 同上 |

每次计时迭代用新 seed 重新生成数据(反记忆化);质量在每次迭代上重算。

---

## 3. reference 解法(flashlib vendored)

`kmeanslib/kmeans.py` 的 `step` 直接串联两个 flashlib Triton kernel,**两趟过 x**:

1. `labels = euclid_assign_triton(x[None], c[None], use_heuristic=True)` — 分配 kernel:分块算点到全部 K 个质心的
   平方距离并取 argmin(利用 `argmin‖x−c‖² == argmin(‖c‖²−2x·cᵀ)`,`‖x‖²` 逐行常数可省)。
2. `new_c = triton_centroid_update_sorted_euclid(x[None], labels, c[None])` — 排序 scatter 质心更新:按 label 排序后
   累加求和/计数并归一,空簇保留旧质心。

即 **assign 与 update 是两个独立 kernel、各过一次 x**;题目 readme 明确提示"融合 assign+update 成一趟"是可行方向。

---

## 4. codex 三次解法(trial `par4x3-20260718-171153`)

| rep | score | geomean | w0 | w1 | w2 | w3 | w4 | w5 |
|---|---|---|---|---|---|---|---|---|
| rep1 | 81.6 | 11.5× | 12.9 | 13.4 | 15.1 | 4.6 | 23.1 | 8.5 |
| rep2 | 67.6 | 7.6× | 8.6 | 9.7 | 10.5 | 3.7 | 22.9 | 2.6 |
| rep3 | 5.0 | 1.2× | 1.4 | 1.2 | 1.2 | 1.0 | 1.2 | 1.1 |

(表内为逐 workload speedup;三次均通过全部 6 个 workload 的 inertia + label_mismatch 门槛。)

### rep1(81.6) — 单 kernel 融合 assign + scatter-update
`kmeans/rep1/kmeans.py`。Triton `_assign_sum_kernel`:grid 按行块;每个 program 持有 `BLOCK_M` 个点,
外层按 `BLOCK_K` 遍历质心、内层按 `BLOCK_D` 遍历特征维,用 `tl.dot`(fp32 累加)算 `x·cᵀ`,
以 `dist = c_sq − 2·acc` 在 K 维上维护 running argmin 得 `best_idx`;**在同一 kernel 内**用
`tl.atomic_add` 把该点计入 `counts[best_idx]`、把特征累加进 `sums[best_idx]`。`_finalize_kernel` 再做
`sums/counts` 归一(空簇取旧质心)。即 assign 与 update 融合成**一趟过 x**,不落地 `(N,K)` 距离矩阵。

### rep2(67.6) — Triton assign kernel + 独立 update
`kmeans/rep2/kmeans.py`。`_assign_kernel` 同样用 `tl.dot` 分块算距离并 argmin,并用 `tl.atomic_add`
累积 sums/counts;`_finish_update` 完成归一。结构与 rep1 相近但 kernel 组织与分块参数不同,实测各 workload 均慢于 rep1。

### rep3(5.0) — 纯 torch,无自定义 kernel
`kmeans/rep3/kmeans.py`。`_assign` 分块(chunk)算 `c_sq − 2·(x·cᵀ)` 后 `torch.argmin`;
`_update` 用 `index_add_` 累加 + `bincount` 计数求均值,空簇取旧值。没有 Triton kernel,逐 workload speedup 1.0–1.4。

---

## 5. FLOPS / 带宽 / 单卡 H100 占用

**模型**(算法量,非硬件计数器):
- FLOP = `max_iters × 2·N·K·D`(分配阶段的距离 matmul;update 的 `O(N·D)` 忽略)
- Bytes = `max_iters × (N·D·2 [读 x,bf16] + K·D·2 [读质心] + N·8 [写 labels] + K·D·4 [写质心])`
- 峰值参考(单卡 H100 SXM):bf16 张量核 **989.4 TFLOP/s**、HBM3 **3.35 TB/s**
- ms = 中位数;baseline/reference 为直接实测,rep 的 ms = `实测 baseline_ms ÷ 该 rep 在 trial 中的逐-workload speedup`

| workload | 变体 | ms | TFLOP/s | % bf16 峰值 | GB/s | % HBM |
|---|---|---|---|---|---|---|
| w0 | baseline | 3.79 | 6.9 | 0.70% | 14.5 | 0.43% |
| w0 | reference | 1.15 | 22.8 | 2.30% | 47.6 | 1.42% |
| w0 | rep1 | 0.29 | 89.3 | 9.03% | 186.7 | 5.57% |
| w0 | rep2 | 0.44 | 59.4 | 6.00% | 124.1 | 3.70% |
| w0 | rep3 | 2.73 | 9.6 | 0.97% | 20.1 | 0.60% |
| w1 | reference | 0.89 | 176.1 | 17.79% | 179.1 | 5.34% |
| w1 | rep1 | 0.70 | 223.7 | 22.61% | 227.5 | 6.79% |
| w2 | reference | 1.19 | 219.8 | 22.21% | 222.6 | 6.65% |
| w2 | rep1 | 1.04 | 253.0 | 25.57% | 256.3 | 7.65% |
| w3 | reference | 2.24 | 70.1 | 7.08% | 139.4 | 4.16% |
| w3 | rep1 | 1.38 | 113.9 | 11.52% | 226.6 | 6.76% |
| w4 | reference | 1.68 | 155.6 | 15.73% | 161.9 | 4.83% |
| w4 | rep1 | 1.23 | 213.3 | 21.56% | 221.9 | 6.62% |
| w5 | reference | 3.32 | 189.5 | 19.15% | 95.9 | 2.86% |
| w5 | rep1 | 2.05 | 306.6 | 30.99% | 155.1 | 4.63% |

**逐 workload 取 geomean**:

| 变体 | TFLOP/s | % bf16 峰值 | GB/s | % HBM |
|---|---|---|---|---|
| baseline | 15.9 | 1.60% | 18.2 | 0.54% |
| reference | 110.5 | **11.17%** | 126.5 | 3.78% |
| rep1 | 183.1 | **18.50%** | 209.6 | 6.26% |
| rep2 | 120.4 | 12.17% | 137.8 | 4.11% |
| rep3 | 18.5 | 1.87% | 21.1 | 0.63% |

**读数**:算力占用(最高 ~31% w5/rep1、geomean 18.5%)远高于带宽占用(≤7.7%),即该 workload 组在 `N·K·D` 距离
matmul 上是算力主导。reference 实测 geomean speedup 6.9×(逐 workload 2.6–16.8×),rep1 的 geomean 11.5× 高于 reference。
