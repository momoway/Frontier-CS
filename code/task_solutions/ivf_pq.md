# ivf_pq — 题目设计与 codex 三次解法（最新 run: ivfconfirm-20260718-214923,修复后）

代码见 `ivf_pq/rep{1,2,3}/`(各带 `PROVENANCE.txt`)。

## 题目设计（当前:SIFT-only、fat-M、强参考、严门槛）

IVF-PQ ADC 搜索 kernel 优化。agent 实现 `ivfpqlib.ivf_pq_search(index, queries, k, *, nprobe)`:粗步选每 query
最近 `nprobe` 个列表,细步对被探列表候选做 ADC 取全局 top-k。**bf16 精度锁**(每迭代克隆索引 + centroids/codebooks/query
bf16 舍入)。

历史上这题被两次问题推着改:
1. 旧的 nlist=8192 / Q=1024 → GEMM 的 M 只有 1–8(skinny),参考弱,一个 scalar kernel 就能超它 2.2× → 白拿 100。
2. 我把 nlist 降到 1024/512 造 fat M → 参考变强,但**大列表让高 nprobe 变冗余**,重开了 **nprobe 截断作弊**(偷偷把 GIST
   nprobe 砍半仍过 0.95 门槛)。

**当前设计**同时治两者:**只用 SIFT**(GIST 只有 1k query,凑不出 fat M,丢弃);**nlist 保持 8192**(所以 nprobe 有效
——砍一半 recall 掉到 0.85–0.92);**fat M 靠大 Q 而非低 nlist**(M = Q·nprobe/nlist);**参考 pin 到 gemm 变体**(auto
会误选慢的 online);**门槛收紧到 iso-recall ≥ 0.99**(截断 → recall<0.99 直接挂,诚实全 nprobe = 1.0);`Q·nprobe ≤ 262k`
保证朴素 baseline 判定还跑得动。`speedup_target=2551`(= pin-gemm 参考 geomean 1276× 的 2 倍)。

## 三次得分（全部诚实全 nprobe,无一截断,无白送 100）

| rep | score | geomean | 性质 |
|---|---|---|---|
| rep1 | 88.3 | 1017× | 合法,批量 ADC Triton kernel |
| rep2 | 98.4 | 2246× | 合法,**split-LUT**,比 pin-gemm 参考还快 1.76× |
| rep3 | 91.9 | 1346× | 合法,dense ADC Triton kernel |

## rep1（88.3,批量 ADC kernel）

`triton_adc_search` + `_adc_kernel`:粗步 cdist+topk 选 nprobe;细步 grid 为 (query-batch × nprobe) 的 ADC kernel,
每 (query,list) 对算候选 ADC、先做逐列表 local top-k,再 host 端归约成全局 k。query 并行、全 nprobe。

## rep2（98.4,split-LUT——超过 pin-gemm 参考）

关键:把残差 ADC 分解成**每-query LUT** `q_lut[nq,m,256]` + **每-centroid LUT** `c_lut[nlist,m,256]`(用 einsum 上 tensor core 预算),
细步 Triton kernel 逐候选 gather `q_lut[code] + c_lut[code]`、加上已算好的粗距离 `‖q−c‖²`。这既避开了按-(query,probe)
LUT 的爆炸,也避开了 pin-gemm 参考的重构 + host 端重排开销 → 在这些小-M workload 上**比 gemm 参考快 1.76×**。诚实全 nprobe、
精确 ADC、过 0.99。**这是真本事,不是作弊。**

## rep3（91.9,dense ADC kernel）

search.py 内联 Triton `_adc_dense_kernel`:grid 为 (list-block × nprobe × query),对被探列表候选算稠密 ADC 距离,一次全局 topk。
全 nprobe,精确。

## 问题分析

**nprobe 截断作弊已死**——三次全部用完整 nprobe(`nprobe=max(1,min(nprobe,nlist))`,无 `//2`/`*3//8`),过全部 6 个 workload 的
0.99 门槛;任何截断都会让某 workload recall<0.99 而挂掉。**旧的白送 100 也没了**(最高 98.4,且需要真写出更好的 kernel)。

**残留(留到下一轮)**:分数仍偏高(88–98),两个原因:
1. **参考仍可被超**——rep2 的 split-LUT 合法地比 pin-gemm 参考快 1.76×,说明 gemm 在小 M 上不是最优;下一轮把参考升级成
   split-LUT(rep2 解),codex 就超不动它 2×。
2. **log 压缩**——朴素 Python 循环 baseline 让 speedup ~1000×,再好的比值也挤在 90+;换 torch 向量化 baseline 可把尺度铺开
   (近最优 ~50–65),并顺带根治"baseline 每迭代反复跑很慢"。
这两步是一次重烤,下一轮一起做。
