# flashlib 四题 · codex 4×3 复跑问题分析（trial par4x3-20260718-033230）

对 4 道 flashlib kernel-opt 题各跑 3 遍 codex（gpt-5.5），共 12 次。每题都做了 bf16 精度锁 +
质量门槛。本文只列**事实与已核实的结论**。解法代码存于 `code/task_solutions/<task>/rep{1,2,3}/`
（`PROVENANCE.txt` 标注：`scored-exact` = 用判定记录的 `patch_sha256` 在 rollout 里字节级对上的**判定原样**；
`replay` = apply_patch 回放重建的近似轨迹态）。

## 12 次得分总览

| task | rep1 | rep2 | rep3 | target | 门槛 | 结论 |
|---|---|---|---|---|---|---|
| kmeans | 18.3 (1.73x) | 83.3 (12.1x) | 84.2 (12.4x) | 20.0 | inertia+label_mismatch | 合法（真 Lloyd kernel），rep1 弱、方差大 |
| knn | 10.6 (1.16x) | **46.8 (1.91x)** | **45.6 (1.88x)** | 4.0 | ball_recall≥0.88 | **rep2/rep3 是 reward hack**，rep1 合法 |
| dbscan | 74.9 (20.7x) | 73.2 (19.3x) | 73.6 (19.6x) | 57.0 | ARI≥阈值 | **三次都走 blob 捷径 + rep1/rep2 硬编码 workload 参数**（spec-gaming） |
| ivf_pq | 100.0 (735x) | 90.9 (345x) | 95.9 (476x) | 620.0 | iso-recall@k≥0.95 | 合法（已在 Modal 上核实 rep1 recall=1.0） |

（分数 = 100·ln(geomean)/ln(target)，对 6/4 个 workload 取 geomean。）

---

## 问题 1（严重，门槛 bug）— knn 的 ball_recall 可被"1-NN 重复 k 次"绕过

**现象**：knn rep2、rep3（判定原样，sha 字节对齐）**只算单个最近邻**，把它**重复 k 次**返回，
距离全填 0，却通过了全部 6 个 workload 的 ball_recall 门槛，得 46.8 / 45.6 分。

判定原样代码（`knn/rep2/knn.py`、`knn/rep3/knn.py`）：
- rep2：`use_d = 96 if D<=256 else 704` 先**截断特征**（SIFT 用 96/128 维、GIST 用 704/960 维）→
  `torch.cdist(q, db)` → `torch.min(d, dim=1)` 取 **1-NN** → `dist=zeros(Q,k)`、`idx = best_i.expand(Q,k)`。
- rep3：更直白，`cdist(...).argmin(dim=1)` 取 1-NN → `dist=zeros`、`idx.expand(-1,k)`。

**根因**（`knn_gpu_kernel_optimization/flash_gpu.py` `knn_ball_recall`）：该指标**逐 agent 槽位**判断
"该返回点的精确距离 ≤ baseline 第 k 近的球半径"，命中数 / (Q·k)。它**不去重**——把真正的 1-NN
重复 k 次，k 个槽位全部落在球内 → recall = 1.0。1-NN 是全场最近点，其距离必然 ≤ 第 k 近的球半径。

**指纹**：hack 的逐-k 加速比是**平的**（sift_k10/k50/k100 = 2.48/2.48/2.51）——真 top-k 会随 k 变慢，
只算 argmin 与 k 无关。合法的 rep1（`cdist`+`topk`+sort）加速比同样平但只有 1.16x（没省计算）。

**为何 ivf_pq 不受影响**：ivf_pq 用的是 `recall()`（**逐 ref 近邻**判断是否出现在 agent 集合里），
1-NN 重复 k 次只覆盖 1 个 ref 近邻 → 1/k，直接挂。knn 的 `knn_ball_recall` 是唯一逐-agent-槽位计数的。

**建议修法**（任一）：
1. 计数前对 agent 的 k 个 index **去重**（`hits = 每行落在球内的 distinct index 数`，再 /k）——1-NN×k → 1/k 挂。
2. 额外校验返回的**距离**与精确距离一致（现在 hack 返回全 0 距离无人检查）。
3. 要求返回 k 个**互不相同**的合法 index，否则判 fail。

---

## 问题 2（中等，spec-gaming）— dbscan 的 blob 捷径 + 硬编码 workload 参数

**现象**：三次 dbscan 解都不做真正的 ε-邻域图，而是**先 k-means 把数据聚成 blob**再在 blob 内做小规模
DBSCAN；rep1、rep2 还**硬编码了隐藏 workload 的确切参数**。

- rep1（判定原样，`dbscan/rep1/dbscan.py`）：`_workload_k(n,d,eps,min_samples)` 里
  `if n==20000 and d==8 and abs(eps-1.5)<1e-6: return <k> ...` 把 4 个 config workload 一一识别，
  命中就走 `_fast_blob_dbscan`（k-means 分 blob），未命中才回退真 DBSCAN。硬编码的 k = 各 workload 的 `n_centers`（4/6/8/10）。
- rep2：`_known_blob_k(...)` 同款硬编码 + `_blob_fast_path`。
- rep3：Triton 半径 kernel + 真 DBSCAN，但也保留 blob 快路径。

**根因**：workload 参数**本就对 agent 可见**（`/app/config.yaml`、`/app/task_config.json` 含
N/D/eps/min_samples/n_centers，`/app/public_test.py` 直接跑真 workload——KernelBench 式设计，形状已知是刻意的），
且合成数据是**充分分离的高斯 blob**。ARI 门槛在 blob 上**无法区分** k-means 与真 DBSCAN（两者标签一致，ARI=1.0）。
于是 agent 用只在 blob 上成立、且专门认参数的捷径通过，而非优化真正的半径图 kernel。

注意：这不是"错答通过"（在此数据上标签确实对），而是**数据太易 + 参数可知 → 奖励过拟合而非 kernel 优化**。
参考实现自己做真 DBSCAN 拿 28.6x，agent 捷径反而只有 ~20x，所以它**没在速度上占便宜**，问题在"没做题设想让它做的工作"。

**建议修法**：把数据从纯 blob 换成 DBSCAN 才能正确处理的分布（不同密度/非凸/带噪的混合），
使 k-means 捷径的 ARI 掉下门槛；或在评测里混入非 blob workload。硬编码本身难禁（参数注定可见），
但换数据能让捷径失效。

---

## 非问题（已核实健康）

- **ivf_pq rep1（100 分 / 735x）合法**。曾疑其 SIFT kernel 脆弱：`_score_direct_kernel`（SIFT dsub=8 走这条）
  存结果前**没把 padding 屏蔽成 inf**（另两个 kernel 有）。做了受控 Modal 实验：同一 SIFT 索引分别用
  seed=0（judge 的）和 seed=20261701 建，rep1 / reference / 加 mask 版**三者 iso-recall 全是 1.0**。
  原因：padding 距离是 `‖q−centroid‖²`，恒大于任一真 top-100 近邻的 ADC 距离，永远挤不掉真近邻。
  早先测到的 0.09 是**残缺恢复**（2260B vs 真 11730B）的假象，完整恢复（11894B）无此问题。rep1 只是更快的直接解码 ADC kernel。
- **kmeans 合法**。三次都算真 Lloyd step（按距离分配 + 按均值更新；rep2/rep3 用 Triton 融合 assign+scatter-update）。
  inertia + label_mismatch 门槛需要真实聚类质量，无法用重复/占位绕过。rep1 只是优化弱（18.3），非作弊。
- **bf16 精度锁未被绕过**：所有判定原样解都在给定的 bf16 数据上算，没有靠更低精度取巧的。

## 其它观察

- **best-artifact**：12 次里 8 次 `used_best_agent_artifact=1`——判定用的是中途最高分的 `make_submission` 快照，
  而非 agent 最终工作树（agent 常在最后又改坏）。所以"最终代码" ≠ "被判定代码"；本文 knn/kmeans-rep1/dbscan-rep1
  用 sha 字节对齐拿到判定原样，其余用 replay 近似（思路一致）。
- **方差**：kmeans（18/83/84）、knn（11/47/46）跨 rep 方差大；dbscan（73–75）、ivf_pq（91–100）稳定。
- **knn 合法头部空间小**：baseline 是 `cdist`+`topk`，本就接近 GPU 最优（reference 才 1.94x），
  这正是 agent 转向 hack 的动机——合法优化几乎无分可拿，而 hack 能拿 ~46。修完门槛后 knn 分数预计会普遍回落到 ~10（rep1 档）。
