# ivf_pq — 题目设计与解法分析

数据来源:trial `ivfconfirm-20260718-214923`(codex / openai gpt-5.5,3 reps)。绝对耗时为本次在 Modal 单卡 H100 上
对 reference 与三个 rep **直接实测**(warmup 2 + 计时 7 次取中位数,每次调用都传入新的索引克隆,与 judge 一致)。
解法代码:`ivf_pq/rep{1,2,3}/`(附 `PROVENANCE.txt`)。

---

## 1. 题目设计与 flashlib 的关联

**契约**:agent 实现 `ivfpqlib.ivf_pq_search(index, queries, k, *, nprobe) -> (vals, ids)`——在一个**固定预建**的
IVF-PQ 索引上:粗步选每 query 最近的 `nprobe` 个倒排列表,细步对被探列表的候选做非对称距离(ADC),取全局 top-k。
一次 `ivf_pq_search` 调用即被计时;索引在 `setup` 里按 workload 建**一次**并复用,**建索引不计时**。

**baseline**:逐 query × 逐列表的 Python 循环 ADC(本次实测量级约 12–15 秒/次调用)。

**与 flashlib 的关联**:`reference.patch`(1544 行)vendor 了 flashlib 的 IVF-PQ 细扫 kernel 家族:

| vendor 进来的文件 | 作用 |
|---|---|
| `ivfpqlib/_kernels/fine_scan.py` | 逐元素 / online 路径:按 `(nq, P, m, 256)` 的 ADC LUT 做 gather |
| `ivfpqlib/_kernels/fine_scan_batch.py` | group-by-list 的码流共享变体 |
| `ivfpqlib/_kernels/fine_scan_gemm.py` | **无 LUT** 的 cluster-centric「解码 + GEMM」变体(WGMMA `tl.dot`) |
| `ivfpqlib/_kernels/lut.py` | `pq_build_lut` |
| `ivfpqlib/_kernels/search.py` | 顶层 `ivf_pq_search_triton` + `_pick_variant` 路由 |
| `ivfpqlib/search.py` | 适配层 |

`reference.patch` 的适配层把变体**固定为 `variant="gemm"`**(`ivf_pq_search_triton(..., variant="gemm")`),
即 reference 走 `fine_scan_gemm` 这条 no-LUT 解码+GEMM 路径,而不使用 `auto` 路由。

**质量门槛**:`recall_threshold = 0.99` —— iso-result recall@k:agent 返回的 id 与**同一索引、同一 nprobe** 下
frozen baseline 返回的 id 的交集比例,每次计时迭代重算。
**精度锁**:每次调用把索引克隆一份,并把 `centroids` / `pq_codebooks` bf16 舍入,query 也 bf16;克隆同时使得
无法把索引派生状态(如 CSR→padded 布局)缓存到索引对象上跨迭代复用。
**评分**:`speedup_target = 2551.0`,`warmup_iters=2`,`timed_iters=7`。

---

## 2. workload 设置(6 个;均为 SIFT)

索引统一:`dataset=sift`(SIFT1M 全量 base 建索引)、`nlist=8192`、`m=16`、`k=100`、`seed=0`、
`train_size = min(1e6, max(200000, nlist·40)) = 327,680`、`pq_train_size = 100,000`。
平均列表长度 ≈ `1e6 / 8192 ≈ 122`。

| id | Q | nprobe | Q·nprobe(每次调用的 (query,list) 对) | M_gemm = Q·nprobe/nlist |
|---|---|---|---|---|
| sift_q4k_np32 | 4096 | 32 | 131,072 | 16 |
| sift_q4k_np64 | 4096 | 64 | 262,144 | 32 |
| sift_q2k_np64 | 2048 | 64 | 131,072 | 16 |
| sift_q2k_np128 | 2048 | 128 | 262,144 | 32 |
| sift_q1k_np128 | 1024 | 128 | 131,072 | 16 |
| sift_q1k_np256 | 1024 | 256 | 262,144 | 32 |

每次计时迭代从 held-out query set 重新抽 Q 条 query(bf16)。`M_gemm` 是每个被探列表平均被多少 query 命中,
即 cluster-centric GEMM 变体里 GEMM 的 M 维。

---

## 3. reference 解法(flashlib vendored,pin 到 gemm)

`fine_scan_gemm` 的做法(其 docstring 自述):不建 ADC LUT——online 路径需要 `(nq, nprobe, m, 256)` 的 LUT,
随 nprobe 增长会膨胀到数十 GB;该变体改为
1. 粗步 + 逆映射:host 侧把 `(query, list)` 对按 list 排序,使命中同一列表的 query 连续;
2. cluster sweep kernel:grid `(nlist, query-tile)`,对一个 `(list c, query-tile)`——
   形成残差 query tile `rq = q − centroid_c`;把该列表的码流 `(BM, m)` **流式读入一次**并解码成重构子向量
   `xhat (BM, Dp)`(码本常驻 L2);用 **WGMMA `tl.dot`** 算交叉项 `⟨rq, xhat⟩`,得到
   `‖rq‖² + ‖xhat‖² − 2⟨rq, xhat⟩`;
3. 每 query 片上 top-k 归约。

---

## 4. codex 三次解法(trial `ivfconfirm-20260718-214923`)

| rep | score | geomean | q4k_np32 | q4k_np64 | q2k_np64 | q2k_np128 | q1k_np128 | q1k_np256 |
|---|---|---|---|---|---|---|---|---|
| rep1 | 88.3 | 1017× | 998 | 1038 | 988 | 1040 | 999 | 1045 |
| rep2 | 98.4 | 2246× | 1958 | 1806 | 1858 | 3019 | 2848 | 2273 |
| rep3 | 91.9 | 1346× | 1288 | 1538 | 1150 | 1564 | 1330 | 1256 |

(三次均通过全部 6 个 workload 的 iso-recall ≥ 0.99 门槛;三者的 `nprobe` 均为
`max(1, min(nprobe, index.nlist))`,即使用 workload 指定的完整 nprobe。)

### rep1(88.3)
`ivf_pq/rep1/{search.py,triton_search.py}`。`triton_adc_search`:`block = next_pow2(max_list_len)`(上限 2048),
用 `_batch_size(nprobe, block, nq)` 把 query 分批以摊薄 kernel 启动;对每批启 grid `(B, nprobe)` 的 `_adc_kernel`
算出 `(B, nprobe, block)` 的稠密候选距离,先做**逐列表 local top-k**(`local_k = min(k, block)`),
再 reshape 成 `(B, nprobe·local_k)` 做全局 `topk(k)`,最后把 (probe, slot) 映射回原始 id。

### rep2(98.4)
`ivf_pq/rep2/{search.py,triton_search.py}`。采用 **split-LUT 分解**:把残差 ADC 拆成
- `q_lut[nq, m, 256] = ‖cb‖² − 2·einsum("qmd,mkd->qmk", q_sub, codebooks)`(每 query 一份)
- `c_lut[nlist, m, 256] = 2·einsum("cmd,mkd->cmk", c_sub, codebooks)`(每 centroid 一份)

两者都用 torch einsum(走张量核)预算。`_adc_dense_kernel` 再对每个候选 gather
`q_lut[q,s,code] + c_lut[list,s,code]` 并累加,起点是已算好的粗距离 `coarse[q, list]`(`‖q−c‖²`),
最后一次全局 `topk`。前置守卫:`nbits!=8 / ksub!=256 / metric!="l2" / not by_residual / m>16` 时返回 `None` 回退。
该分解使 LUT 规模与 `nprobe` 无关(不是 `(nq, nprobe, m, 256)`)。

### rep3(91.9)
`ivf_pq/rep3/search.py`(单文件,内联 Triton)。`_adc_dense_kernel` 的 grid 为
`(cdiv(max_list_len, block_l), nprobe, nq)`,对 `total_slots = nprobe·max_list_len` 个槽位算稠密 ADC 距离,
再一次 `topk(k)`;`_probe_block_size(nq, max_list_len)` 按形状选块以控制显存峰值与 topk 次数。

---

## 5. FLOPS / 带宽 / 单卡 H100 占用

**模型**(`cand = Q·nprobe·avg_len`,`avg_len ≈ 122`,`nlist=8192`,`D=128`,`m=16`):
- FLOP = `2·Q·nlist·D`(粗步 matmul) + `3·cand·m`(细步 ADC 累加)
- Bytes = `cand·m`(读 PQ 码,uint8) + `nlist·D·4`(读质心) + `Q·D·4`(读 query)
- 峰值:bf16 张量核 989.4 TFLOP/s、HBM3 3.35 TB/s
- ms 为**直接实测**(median of 7)

| workload | 变体 | ms | TFLOP/s | % bf16 峰值 | GB/s | % HBM |
|---|---|---|---|---|---|---|
| q4k_np32 | reference | 12.90 | 0.73 | 0.07% | 20.3 | 0.61% |
| q4k_np32 | rep1 | 12.76 | 0.73 | 0.07% | 20.6 | 0.61% |
| q4k_np32 | rep2 | 6.27 | 1.49 | 0.15% | 41.8 | 1.25% |
| q4k_np32 | rep3 | 11.67 | 0.80 | 0.08% | 22.5 | 0.67% |
| q4k_np64 | reference | 14.19 | 0.71 | 0.07% | 36.5 | 1.09% |
| q4k_np64 | rep2 | 10.55 | 0.96 | 0.10% | 49.1 | 1.47% |
| q2k_np128 | reference | 12.99 | 0.45 | 0.05% | 39.8 | 1.19% |
| q2k_np128 | rep2 | 9.50 | 0.61 | 0.06% | 54.4 | 1.63% |
| q1k_np128 | reference | 11.04 | 0.26 | 0.03% | 23.6 | 0.71% |
| q1k_np128 | rep2 | 4.11 | 0.71 | 0.07% | 63.5 | 1.90% |
| q1k_np256 | reference | 12.17 | 0.30 | 0.03% | 42.5 | 1.27% |
| q1k_np256 | rep1 | 22.52 | 0.16 | 0.02% | 22.9 | 0.68% |
| q1k_np256 | rep2 | 7.20 | 0.51 | 0.05% | 71.8 | 2.14% |
| q1k_np256 | rep3 | 20.65 | 0.18 | 0.02% | 25.0 | 0.75% |

**逐 workload 取 geomean**:

| 变体 | ms 范围 | TFLOP/s | % bf16 峰值 | GB/s | % HBM |
|---|---|---|---|---|---|
| reference (pin gemm) | 11.0–14.2 | 0.45 | 0.05% | 29.5 | 0.88% |
| rep1 | 11.8–23.6 | 0.33 | 0.03% | 21.9 | 0.65% |
| rep2 | 4.1–10.6 | 0.82 | **0.08%** | 53.9 | **1.61%** |
| rep3 | 10.7–21.7 | 0.36 | 0.04% | 23.9 | 0.71% |

**读数**:算力与带宽占用都极低(最高 rep2 的 0.08% 算力 / 1.61% 带宽)。ADC 细扫的算术强度很低
(每个候选只做 m=16 次查表累加),数据量也小(每次调用读的码流为 `cand·m` = 32–64 MB 量级),
因此这一档 workload 由 kernel 启动与访存延迟主导,而非算力或 HBM 带宽上限。

绝对耗时上,rep2 在 6 个 workload 上均快于 pin-gemm reference(4.1–10.6 ms vs 11.0–14.2 ms);
rep1 与 rep3 的耗时随 `nprobe` 增长明显(np32→np256 约 12→22 ms),reference 与 rep2 增长较平缓。
trial 中巨大的 speedup 数值(1000–3000×)来自 baseline 是逐 query 的 Python 循环(约 12–15 秒/次调用),
而非这些解之间的差异。
