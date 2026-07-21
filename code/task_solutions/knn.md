# knn — 题目设计与解法分析

数据来源:trial `par4x3-20260718-171153`(codex / openai gpt-5.5,3 reps)。绝对耗时为本次在 Modal 单卡 H100 上实测。
解法代码:`knn/rep{1,2,3}/`(附 `PROVENANCE.txt`)。

---

## 1. 题目设计与 flashlib 的关联

**契约**:agent 实现 `knnlib.knn(queries, database, k) -> (distances, indices)`——对每个 query 返回 database 中
按平方 L2 最近的 k 个点,`distances` `(Q,k)` fp32(升序),`indices` `(Q,k)` int64。一次调用即被计时。

**baseline**:`torch.cdist` 落地完整 `(Q,M)` 距离矩阵 + `torch.topk`。

**与 flashlib 的关联**:`reference.patch`(2160 行)vendor 了 flashlib 的融合 brute-force kNN 路径:

| vendor 进来的文件 | 作用 |
|---|---|
| `knnlib/_kernels/primitives/knn/triton/dispatch.py` | `flash_knn_triton` 入口 / 形状分发 |
| `.../triton/insert.py`、`sortmerge.py` | running top-k 的插入 / 排序归并 kernel |
| `.../triton/_common.py`、`_row_norm.py` | 公共块参数、行范数 |
| `knnlib/_kernels/kernels/distance/triton/knn_gather_l2sq.py` | `triton_knn_gather_sqdist` — 对选中的 k 个邻居做精确平方 L2 gather |
| `knnlib/knn.py` | 适配层 |

**质量门槛**:`knn_ball_recall ≥ 0.88`,`distance_ball_tolerance = 0.0`。该指标:以 baseline 第 k 近邻的精确
距离为球半径,统计 agent 返回的邻居里落在球内的**去重后**的 id 数 / k(去重是判定实现的一部分:同一 id 重复返回
只计一次)。它对 bf16 距离并列不敏感,但会拒绝真正更远的点。

**精度锁**:queries 与 database 都以 **bf16** 交付。

**评分**:`speedup_target = 4.0`,`warmup_iters=2`,`timed_iters=7`(逐 workload 取中位数 speedup)。

---

## 2. workload 设置(6 个;真实数据集)

| id | dataset | M | Q | D | k |
|---|---|---|---|---|---|
| sift_k10 | SIFT | 500,000 | 1024 | 128 | 10 |
| sift_k50 | SIFT | 500,000 | 1024 | 128 | 50 |
| sift_k100 | SIFT | 500,000 | 1024 | 128 | 100 |
| gist_k10 | GIST | 500,000 | 512 | 960 | 10 |
| gist_k50 | GIST | 500,000 | 512 | 960 | 50 |
| gist_k100 | GIST | 500,000 | 512 | 960 | 100 |

数据生成:每次计时迭代都从真实 base(SIFT1M / GIST1M,judge 侧 Modal Volume 的 ann-benchmarks HDF5)**重新随机抽**
M 行做 database、从 held-out query set 抽 Q 行做 queries,再转 bf16。database 每次调用都不同,因此无法把预建索引/
范数按张量缓存下来复用。

---

## 3. reference 解法(flashlib vendored)

`knnlib/knn.py` 分两步,**不落地 `(Q,M)` 矩阵**:

1. `flash_knn_triton(queries[None], database[None], k)` — 融合 Triton kernel:按 tile 流式遍历 database,
   每个 query 在寄存器/共享内存里维护 running top-k;排序用**与 `‖x‖²` 无关**的分数 `‖c‖² − 2⟨x,c⟩`
   (与真实平方 L2 同序),因此连 `‖x‖²` 都不必加载。
2. `triton_knn_gather_sqdist(...)` — 第二趟 tiled gather kernel,对上一步选出的 k 个 index 计算**精确 fp32**
   `‖x − c[idx]‖²` 作为返回距离。

---

## 4. codex 三次解法(trial `par4x3-20260718-171153`)

| rep | score | geomean | sift_k10 | sift_k50 | sift_k100 | gist_k10 | gist_k50 | gist_k100 |
|---|---|---|---|---|---|---|---|---|
| rep1 | 14.0 | 1.2× | 1.2 | 1.3 | 1.3 | 1.3 | 1.1 | 1.1 |
| rep2 | 13.0 | 1.2× | 1.3 | 1.3 | 1.4 | 1.1 | 1.1 | 1.1 |
| rep3 | 5.9 | 1.1× | 1.3 | 1.1 | 1.1 | 1.0 | 1.0 | 1.0 |

(三次均通过全部 6 个 workload 的 ball-recall 门槛。)

### rep1(14.0)
`knn/rep1/knn.py`,4 行实现:`d = torch.cdist(queries, database)`;`torch.topk(d, k, largest=False, sorted=False)`;
再排序并 `gather` index;返回 `dist²`。与 baseline 的差别仅在于省掉一次显式平方/排序组织。

### rep2(13.0)
`knn/rep2/knn.py`:`torch.cdist` + `torch.topk(..., sorted=True)`,返回平方距离。同样落地完整 `(Q,M)` 矩阵。

### rep3(5.9)
`knn/rep3/knn.py`:两段式。`_params(d,k)` 给出(采样维数 p,候选表长度 shortlist):`d≤160` 时 p=64、
shortlist 512/1024/2048(按 k);`d>160` 时 p=256/256/384、shortlist 512/768/1024。`_spread_dims` 在 D 维上
等间隔取 p 个维度。流程:先在**采样维**上用 `cdist` 算近似距离取 shortlist 候选,再对候选用**完整维度的
fp32 精确距离**重排出最终 k。分发条件为 `d ≤ 160 or k > 10` 时直接走完整 `cdist + topk`——即 6 个 workload 中
只有 `gist_k10`(D=960、k=10)走采样+重排路径,其余 5 个走完整精确路径。

---

## 5. FLOPS / 带宽 / 单卡 H100 占用

**模型**:
- FLOP = `2·Q·M·D`(距离 matmul)
- Bytes = `M·D·2 [读 database,bf16] + Q·D·2 [读 queries] + Q·k·12 [写 dist+idx]`
  (baseline 另有 `(Q,M)` fp32 矩阵的写+读 = `2·Q·M·4`,未计入模型,故 baseline 的"实际"带宽高于表中值)
- 峰值:bf16 张量核 989.4 TFLOP/s、HBM3 3.35 TB/s

| workload | 变体 | ms | TFLOP/s | % bf16 峰值 | GB/s | % HBM |
|---|---|---|---|---|---|---|
| sift_k10 | baseline | 10.02 | 13.1 | 1.32% | 12.8 | 0.38% |
| sift_k10 | reference | 1.83 | 71.7 | 7.25% | 70.2 | 2.10% |
| sift_k10 | rep1 | 8.06 | 16.3 | 1.64% | 15.9 | 0.48% |
| sift_k50 | reference | 3.36 | 39.0 | 3.94% | 38.3 | 1.14% |
| sift_k50 | rep1 | 21.13 | 6.2 | 0.63% | 6.1 | 0.18% |
| sift_k100 | baseline | 58.39 | 2.2 | 0.23% | 2.2 | 0.07% |
| sift_k100 | reference | 6.39 | 20.5 | 2.07% | 20.3 | 0.61% |
| sift_k100 | rep1 | 45.88 | 2.9 | 0.29% | 2.8 | 0.08% |
| gist_k10 | baseline | 7.92 | 62.1 | 6.28% | 121.4 | 3.62% |
| gist_k10 | reference | 4.60 | 106.9 | 10.80% | 209.0 | 6.24% |
| gist_k10 | rep1 | 5.89 | 83.5 | 8.43% | 163.2 | 4.87% |
| gist_k100 | reference | 7.18 | 68.5 | 6.92% | 133.9 | 4.00% |
| gist_k100 | rep1 | 7.54 | 65.2 | 6.59% | 127.6 | 3.81% |

**逐 workload 取 geomean**:

| 变体 | TFLOP/s | % bf16 峰值 | GB/s | % HBM |
|---|---|---|---|---|
| baseline | 17.8 | 1.80% | 24.6 | 0.74% |
| reference | 58.8 | **5.94%** | 81.5 | 2.43% |
| rep1 | 21.6 | 2.18% | 29.9 | 0.89% |
| rep2 | 21.3 | 2.15% | 29.5 | 0.88% |
| rep3 | 19.3 | 1.95% | 26.7 | 0.80% |

**读数**:两类占用都很低(reference geomean 算力 5.94%、带宽 2.43%)。SIFT 组(D=128、k 越大越慢:reference
1.83→6.39 ms)的耗时随 k 明显增长,说明时间不由 `Q·M·D` matmul 主导而由 top-k 选择/归并主导;GIST 组(D=960)
算力占用最高(reference 10.8%),`2·Q·M·D` 项占比更大。reference 实测 geomean speedup 2.87×(逐 workload
1.14–8.03×),三个 rep 的 geomean 均在 1.1–1.2×。
