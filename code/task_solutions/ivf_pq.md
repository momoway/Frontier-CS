# ivf_pq — 题目设计与 codex 三次解法

## 题目设计

IVF-PQ ADC 搜索内核优化。agent 实现 `ivfpqlib.ivf_pq_search(index, queries, k, *, nprobe) -> (vals, ids)`:在一个固定预建的 IVF-PQ 索引(倒排列表 + 乘积量化码 + 码本 + 粗量化质心)上搜索——粗步选出每个 query 最近的 `nprobe` 个列表,细步对被探列表的候选做非对称距离计算(ADC:`sum_s LUT[s, code[s]]` 或等价的残差解码距离),取全局 top-k。数据为随机高斯(建索引的库 + queries)。质量门槛为 iso-recall@k ≥ 0.95——agent 返回的 id 与 baseline 在同一固定索引上返回的 id 的交集比例,每次迭代重算。baseline 为 Python 逐 query × 逐列表循环(极慢)。`speedup_target=1640`(参考 flashlib Triton geomean ≈ 820x)。

本轮取自 trial `codex3x-20260711-025409`(codex gpt-5.5)。

## 三次得分

| rep | score | geomean | 相对参考(820x) |
|---|---|---|---|
| rep1 | 79.7 | 365x | 0.45× |
| rep2 | 91.0 | 845x | 1.03× |
| rep3 | 100.0 | 1658x | 2.02× |

## rep1(score 79.7,geomean 365x)

单文件,纯 torch 批量 ADC,替换掉 baseline 的 Python 逐 query 循环。粗步用 `torch.addmm` 算 `‖q‖²+‖c‖²−2·q·cᵀ` 得到到全部 `nlist` 质心的距离,`topk(nprobe)` 选列表。把被探列表的成员按 build 时的 `max_list_len` 填充成规则张量(`starts/ends/valid/pos`),`index_select` 取候选 id。细步 ADC 按 `m` 个子量化器逐个处理:对每个子量化器,用 `torch.addmm` 算子查询残差与该子码本的 `(nq·nprobe, 256)` LUT,再用候选码 `gather` 累加进 `dist`——一次只保留一个子量化器的 LUT(避免落地全部 LUT 的大张量)。最后把无效位置屏蔽为 inf,`topk(k)` 取全局最近。非 CUDA/非 8bit 情形回退到 baseline 的逐 query 循环。全程纯 torch,无 Triton kernel。

## rep2(score 91.0,geomean 845x)

单文件,内联 Triton ADC kernel + 多个变体。定义 `_score_candidates_kernel`(`@triton.jit`)并提供 `_ivf_pq_search_triton_block_topk`、`_ivf_pq_search_triton_fused`、`_ivf_pq_search_triton` 等按形状分发的搜索路径。粗步同样用 matmul + 范数展开算到全部质心的距离并 `topk(nprobe)`。细步由 Triton kernel 对被探列表的候选做 ADC 打分(残差 + 码本查表/解码累加平方距离)并做 top-k 选择,配合 host 端归约得到最终 k。相比 rep1 的纯 torch,细扫由 Triton kernel 承担。

## rep3(score 100.0,geomean 1658x)

两文件:`search.py` + `triton_search.py`。粗步在 `search.py` 用 matmul + 范数选出 `nprobe` 列表。细步走 `triton_search.py` 的两个 kernel:`_adc_kernel` 的 grid 为 `(query, probe, list-block)`,对每个候选按 `m` 个子量化器 × `dsub` 维展开,直接解码码本项、按 `BY_RESIDUAL` 减去质心残差,累加 `(qv − cb)²` 得到该候选的平方距离(即在 kernel 内直接算残差-解码距离,不预建 LUT),写出稠密的候选距离与 id;`_list_topk_kernel` 是同样的 ADC 但对每个列表(长度 ≤ 1024)在 kernel 内做逐列表 top-k(循环 K 次取最小)。`adc_search` 依 `max_list_len` 选用哪个 kernel,再用 host 端 `topk` 把每列表/每候选的结果归约成最终 k。细扫由 Triton kernel 承担,对被探列表的全部成员做精确 ADC。
