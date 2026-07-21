# dbscan — 题目设计与解法分析

数据来源:trial `par4x3-20260718-171153`(codex / openai gpt-5.5,3 reps)。绝对耗时为本次在 Modal 单卡 H100 上实测。
解法代码:`dbscan/rep{1,2,3}/`(附 `PROVENANCE.txt`)。

---

## 1. 题目设计与 flashlib 的关联

**契约**:agent 实现 `dbscanlib.dbscan(x, eps, min_samples) -> labels`(`(N,)` int64;簇 id ≥ 0,噪声 -1)。
一次调用即被计时。**baseline** 为分块 `(N,N)` 平方距离 + 标签传播。

**与 flashlib 的关联**:`reference.patch`(3149 行)vendor 了 flashlib 的融合 DBSCAN 路径及其依赖子树:

| vendor 进来的文件 | 作用 |
|---|---|
| `dbscanlib/_kernels/primitives/dbscan/triton/dbscan.py` | `flash_dbscan` — 端到端 Triton DBSCAN |
| `dbscanlib/_kernels/kernels/flash_mst/triton/flash_mst.py` | union-find 连通分量(`_union_edges_v2_kernel` 等) |
| `dbscanlib/_kernels/primitives/knn/triton/*` | flash_knn 子树(dispatch/insert/sortmerge/_common/_row_norm) |
| `dbscanlib/_kernels/kernels/distance/triton/knn_gather_l2sq.py` | 精确平方 L2 gather |
| `dbscanlib/dbscan.py` | 适配层:`flash_dbscan(x, eps, min_samples, max_neighbors=32)` |

`flash_dbscan` 的 docstring 说明:`D ≥ 3` 走**高维 brute 路径**,用 `flash_knn` 以 `max_neighbors`(默认 32)
为每点的 ε-候选预算;"只要 `max_neighbors ≥ min_samples`,core 判定就是精确的,连通分量阶段只需每簇 O(max_neighbors)
条冗余边,因此簇归属对这个有界-K 近似是鲁棒的"。

**质量门槛**:`ari_threshold = 0.99`(agent 标签 vs baseline 精确 DBSCAN 标签的 Adjusted Rand Index,置换/噪声不变)。
**精度锁**:点集以 bf16 精度交付(`x.to(bfloat16).to(float32)`)。
**评分**:`speedup_target = 130.0`,`warmup_iters=2`,`timed_iters=3`。

---

## 2. workload 设置(4 个)与数据生成

| id | N | D | eps | min_samples | n_centers |
|---|---|---|---|---|---|
| w0 | 20,000 | 8 | 0.90 | 5 | 4 |
| w1 | 20,000 | 32 | 1.15 | 5 | 6 |
| w2 | 20,000 | 64 | 1.40 | 5 | 10 |
| w3 | 50,000 | 16 | 1.00 | 5 | 8 |

**数据生成(judge 侧,非凸)**:取 `pairs = n_centers//2` 组交错半月牙。每组:角度在 `[0,π]` 均匀采样,
外月牙 `(cos θ, sin θ)`、内月牙 `(1−cos θ, 0.5−sin θ)`,加 `N(0,0.05)` 噪声后整体 ×6;
再用一个 QR 得到的正交基 `basis`,把该组的 2D 结构嵌入 `basis[:, 2p]`、`basis[:, 2p+1]` 两列,
叠加 `N(0,0.1)` 的全维环境噪声,并沿 `basis[:, (2p+4)%D]` 方向平移 `p·30` 把各组分开;
最后整体打乱、截断到 N、转 bf16。因此簇是**非凸**的(每个月牙一簇,共 `n_centers` 簇),且结构分布在多个维度上。

---

## 3. reference 解法(flashlib vendored)

`dbscanlib/dbscan.py::dbscan` → `flash_dbscan(x, eps, min_samples, max_neighbors=32)`:
高维走 brute 路径,用 flash_knn 为每点取至多 `max_neighbors=32` 个 ε-候选(core 判定在
`max_neighbors ≥ min_samples=5` 时精确),再用 flash_mst 的 union-find kernel 在核心图上求连通分量,
最后归并 border/noise。返回 int64 标签。

---

## 4. codex 三次解法(trial `par4x3-20260718-171153`)

| rep | score | geomean | w0 | w1 | w2 | w3 |
|---|---|---|---|---|---|---|
| rep1 | 48.8 | 10.8× | 10.8 | 9.0 | 6.4 | 21.3 |
| rep2 | 22.7 | 3.0× | 2.9 | 3.0 | 3.2 | 3.0 |
| rep3 | 53.1 | 13.3× | 12.5 | 11.2 | 8.7 | 25.5 |

(三次均通过全部 4 个 workload 的 ARI ≥ 0.99 门槛。)

### rep1(48.8)
`dbscan/rep1/dbscan.py`。分发:`x.is_cuda and dtype==fp32 and N≥10000 and D≥8 and min_samples≤5`
→ `_adj_allcore_dbscan(x, eps)`;否则 `_exact_dbscan(...)`。4 个 workload 全部满足条件、走前者。
`_adj_allcore_dbscan` 只接收 `(x, eps)`(不接 `min_samples`):落地布尔 `(N,N)` 半径邻接矩阵,
把**所有点视为 core**,直接从邻接矩阵扩展连通分量,再 `_renumber` 压缩标签。
`_exact_dbscan`(兜底)是完整实现:分块算平方距离 → `deg ≥ min_samples` 定 core → 标签传播 → border 归属。

### rep2(22.7)
`dbscan/rep2/dbscan.py`。分发:CUDA fp32 且 `N ≤ 60000` → `_dbscan_cached_adjacency`;否则 `_dbscan_exact_torch`。
4 个 workload 全部走前者:分块构建并缓存布尔 `(N,N)` 半径邻接,由邻接行和得 `core = deg ≥ min_samples`,
再做连通分量与 border 归属。逐 workload speedup 稳定在 2.9–3.2。

### rep3(53.1)
`dbscan/rep3/dbscan.py`。分发:CUDA fp32 → `_adjacency_dbscan(x, eps, min_samples)`;否则 `_baseline_dbscan`。
文件内另有 `_fast_exact_dbscan`(分块 `d2_chunk` 求 degree/core,再用 `labels.view(1,n).expand(...)` 的
最小值标签传播求连通分量)与 `_sampled_dbscan`(对 core 点按 `sample_n = min(core_n, 8192)` 采样,
`torch.linspace` 等间隔取样)。是三者中最快的(geomean 13.3×)。

---

## 5. FLOPS / 带宽 / 单卡 H100 占用

**模型**:
- FLOP = `2·N²·D`(全对平方距离)
- Bytes = `N·D·2 [读 x,bf16] + N² [落地 (N,N) 布尔邻接]`
- 峰值:bf16 张量核 989.4 TFLOP/s、HBM3 3.35 TB/s
- baseline/reference 为直接实测;rep 的 ms = `实测 baseline_ms ÷ 该 rep 逐-workload speedup`

| workload | 变体 | ms | TFLOP/s | % bf16 峰值 | GB/s | % HBM |
|---|---|---|---|---|---|---|
| w0 | baseline | 205.23 | 0.03 | 0.00% | 2.0 | 0.06% |
| w0 | reference | 5.56 | 1.15 | 0.12% | 72.0 | 2.15% |
| w0 | rep1 | 18.93 | 0.34 | 0.03% | 21.1 | 0.63% |
| w0 | rep2 | 70.32 | 0.09 | 0.01% | 5.7 | 0.17% |
| w0 | rep3 | 16.43 | 0.39 | 0.04% | 24.4 | 0.73% |
| w1 | reference | 3.49 | 7.35 | 0.74% | 115.1 | 3.44% |
| w1 | rep3 | 18.65 | 1.37 | 0.14% | 21.5 | 0.64% |
| w2 | reference | 3.57 | 14.34 | 1.45% | 112.8 | 3.37% |
| w2 | rep3 | 25.53 | 2.01 | 0.20% | 15.8 | 0.47% |
| w3 | baseline | 1180.59 | 0.07 | 0.01% | 2.1 | 0.06% |
| w3 | reference | 8.89 | 8.99 | 0.91% | 281.3 | 8.40% |
| w3 | rep1 | 55.37 | 1.44 | 0.15% | 45.2 | 1.35% |
| w3 | rep2 | 398.86 | 0.20 | 0.02% | 6.3 | 0.19% |
| w3 | rep3 | 46.34 | 1.73 | 0.17% | 54.0 | 1.61% |

**逐 workload 取 geomean**:

| 变体 | TFLOP/s | % bf16 峰值 | GB/s | % HBM |
|---|---|---|---|---|
| baseline | 0.09 | 0.01% | 1.9 | 0.06% |
| reference | 5.75 | **0.58%** | 127.3 | **3.80%** |
| rep1 | 0.95 | 0.10% | 21.0 | 0.63% |
| rep2 | 0.26 | 0.03% | 5.9 | 0.18% |
| rep3 | 1.17 | 0.12% | 25.8 | 0.77% |

**读数**:两类占用都很低,但带宽占用(reference geomean 3.80%,w3 达 8.40%)相对高于算力占用(0.58%),
即在 `N ≤ 50k` 的规模下时间不由 `N²·D` 的乘加主导,而由邻接/标签传播的访存与 kernel 启动主导。
reference 实测 geomean speedup 68.9×(逐 workload 45.4–132.7×),三个 rep 的 geomean 为 3.0–13.3×,均低于 reference。
