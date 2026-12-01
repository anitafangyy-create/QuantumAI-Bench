# v2 稿件溯源核对记录（2026-11-23）

核对基准：`v2/paper/main_results.yaml` + 各 EXP 冻结结果 CSV/JSON；聚合定义以
`v2/src/reporting.py`、`v2/src/metrics.py`、`v2/src/canonicalisation.py` 为准。

## 总体判断

冻结结果链完整、可复现（`V2_REPORTING.json` `validation_problems: []`，
12 表 12 图齐全，清单哈希 `V1_FREEZE_MANIFEST.sha256` 全部 OK）。主表绝大多数
数字可溯源到冻结产物。

**修订状态（2026-11-23）**：A1/A2/A3/B1/B2/B3 已在 `manuscript.tex` 中修正，
PDF 已重编译（8 页，0 未定义引用/未定义文献）。修订过程中另修复一处环境性编译
冲突：acmart 内部 binhex 与显式 `amssymb` 重复定义 `\Bbbk`，已将预包改为仅
`amsmath`（稿件未使用 amssymb 专属符号）。下列“已修正”条目保留溯源记录。

数字层面修订完成后，剩余阻塞项均为流程性：致谢/基金、Git 推送、Zenodo/artifact
上传、旧 V1 产物排除（见文末）。

## 已核对一致（可溯源）

| 稿件位置 | 数值 | 溯源 |
|---|---|---|
| §数据集 | 7502 电路 / 192 算法 / 2–60 qubits / 22506 逻辑记录 / 202554 物理记录 | EXP00 `metrics.json`、`circuit_level_statistics.csv` |
| §数据集 | 127 文件（B 61 / A 47 / C 12 / E 7） | EXP00 `artifact_inventory.csv` `reusable` 列 |
| §数据集 | 886 train / 380 test，0 circuit_id 重叠，130 测试电路共享 hash，19 共享组 | EXP00 `metrics.json` `split.*` |
| `tab:cross` 全部 7 行 | MdAPE / MdALE / F10 / U10 | EXP01 `metrics_by_protocol.csv`，四舍五入一致 |
| §重复哈希对照 | 0.24% / 0.40% | YAML `duplicate_control`：RF 0.2441、XGB 0.3961 |
| `tab:canon` | KS 0.856/0.618；coverage 0.930/0.809；raw MdALE 1.183/0.570；C2/C3 clipped 0.866/0.399，F10 0.446/0.294，coverage 0.911 | EXP02 `feature_drift.csv`、`canonicalisation_metrics.csv`（跨 4 模型均值） |
| `tab:adapt` 零射手中位数 | 0.554 dex | EXP03 `adaptation_metrics.csv` raw22 zero-shot 均值 0.55398 |
| `tab:adapt` target_only oracle | 0.0003 | raw22 target_only 均值 0.0002526 |
| `tab:adapt` few-shot 极值 | 1.1×10⁻¹⁴ | 最优行 target_augmentation / rf / seed 11 / ratio 0.01，1.0658e-14 |
| `tab:breakeven` | K = 1 / 1 / 10 / None；150 合法配置 | EXP04 `break_even_summary.csv`、YAML `cost` |
| §成本 | A_full 0.15s@K=1 → 13.2s@K=150；raw surrogate ≈0.02s | EXP04 `workload_scaling.csv` |
| §物理 | 50 配置；worst U10 0.287；runtime HGB 0.05–0.15、ridge 1.6–2.0 dex；8- vs 15-patch | EXP05 `sensitivity_metrics.csv`、`factory_comparison.csv` |

## A 类：投稿前必须修正

### A1. §373–375 跳过原因写反，且漏计 6 条 not_run —— 已修正
- 稿件：“Of 7502 circuits, 4759 were skipped as **single-qubit-only**, 2695 passed
  statevector equivalence, and only 42 failed.”
- 源码 `canonicalisation.py:174`：跳过条件是 `core_o.num_qubits > SEMANTIC_MAX_QUBITS`
  （=10），`notes` 为 “n=12 > 10; statevector intractable”。跳过的是**比特数超限、
  态向量不可解**的大电路，与单量子比特无关。
- 计数闭合：`semantic_validation.csv` 共 7502 行 = 2695 `statevector_equiv` +
  42 `statevector_failed` + 4759 `skipped_qubits` + **6 `not_run`**（5 条大 Grover
  + 1 条 qcb）。稿件漏了这 6 条。
- 改法：改为 “4759 were skipped because the statevector is intractable above 10
  qubits; 6 large Grover circuits were not run; 2695 passed … and 42 failed”。

### A2. §507 Threats 混用已被纠正的旧对数比指标 —— 已修正
- 稿件：“(5 repeats gave 22–30% MdAPE)”。
- `results/evaluation/repeated_runs_summary.json` 的 `mdape_pct` 走 V1 旧脚本
  `scripts/p1_repeated_runs.py`（依赖 V1 `train_models`），口径是中位对数比
  （对应 EXP01 CSV 的 `v1_log_ratio_median_pct`），**不是 V2 纠正后的 MdAPE**。
  V2 冻结跨源 RF MdAPE = 74.20%。且 22–30 区间不准：RF T-count 五重复
  mean 22.01、range 13.95–29.93，下界 22 是均值而非最小值。
- 改法：要么标注 “under the earlier log-ratio error metric, five 80% training
  subsets gave 14–30% median log-ratio error”，要么在 V2 口径下重跑重复实验；
  不能在纠正稿里把旧指标称作 MdAPE。

### A3. §488 速度提升区间缺乏溯源，10⁴ 不成立 —— 已修正
- 稿件：“it is $10^2$–$10^4\times$ faster than full FTRE”。
- `workload_scaling.csv` 中位数 speedup vs A_full（C_surrogate_raw）：
  K=1 → 8.29×，K=150 → 623.14×。逐线路实测 `pipeline_timing.csv`：
  median 3.1×、p90 66.5×、max 3173×。
- 观测量级是 ~10–6×10²（中位数口径），单线路最快约 3.2×10³；**没有任何中位数或
  配置达到 10⁴**，下界 10² 也不成立（K=1 仅 8.3×）。
- 改法：改为 “up to ≈6×10²× in median workload comparisons (≈3×10³× on the
  fastest individual circuit)”，并注明是对 A_full 的中位数加速。

## B 类：聚合口径标注缺失（审稿人易追问）

### B1. `tab:adapt` 四行混用三种聚合口径，且 mixed_source 取值来源不明 —— 已修正
raw22 `adaptation_metrics.csv`（5 seeds × 3 models）：

| 方法 | 稿件值 | 均值 | 中位数 | 最小 | 最大 |
|---|---|---|---|---|---|
| zero_shot | 0.554 | 0.55398 | 0.54860 | — | — |
| target_only @0.01 | 0.0003 | 0.000253 | 5.9e-5 | — | — |
| target_augmentation @0.01 | 1.1×10⁻¹⁴ | 0.00955（中位） | 0.00955 | **1.07e-14**（rf/seed11） | — |
| mixed_source @0.20 | **0.010** | 0.00427 | 0.00314 | 0 | 0.01162 |

- zero_shot / target_only 用的是**跨 seed×model 均值**；target_augmentation 用的是
  **单条最优行最小值**；mixed_source 0.010 对不上任何已定义聚合（接近 hgb 中位数
  0.0113 或最大值 0.0116）。
- 改法：表内统一同一聚合（建议均值或中位数），另设 “best over seeds/models”
  极值列；mixed_source 0.010 必须改回可溯源值；表题写明聚合方式。YAML
  `few_shot_min_*` 本就是极值口径，引用时应注明 “best over calibration seeds
  and models”。

### B2. `tab:canon` C2/C3 是跨四模型均值，表题未注明 —— 已修正
- C2 clipped MdALE 0.8662 = ridge 2.8234 / rf 0.0616 / hgb 0.1972 / xgb 0.3826
  的均值；C3 0.3992 同理；F10 0.4457 / 0.2936 也是四模型均值。ridge 的 2.82 dex
  显著拉高均值，最佳模型实际 0.06–0.20 dex。
- 改法：表题加 “mean over RF/HGB/XGB/Ridge; per-model values in supplementary”；
  C0/C1 coverage 0.930/0.809 同为跨模型均值，一并注明。

### B3. §454 吞吐 23,000 configs/s 来自外推桶 —— 已修正
- 23,561 configs/s 是 `repeated_workload=True` 的 K=500 外推桶；实测 K≤150 时
  raw 吞吐 55.2–7068.4 configs/s。建议注明该值为 500 配置外推桶结果，避免与
  实测 K ∈ {1,10,27,100,150} 区间混淆。

## 遗留流程项（不影响数字一致性）

- 致谢/基金段为空；Author Contributions 仍为通用占位；ORCID 未填（`SUBMISSION_TODO.md`）。
- 本地 2 个提交 + `v2/` 大量未跟踪文件未推送 GitHub；本机无凭据，需用户 push 或
  提供 PAT。Zenodo / ACM artifact review 尚未上传。
- 旧 V1 稿 `paper/manuscript.*` 与仓外 `paper_TQE/` DOCX 链仍含被纠正的旧对数比
  数字，打包提交时必须排除，不能进入 artifact 包。
- 补充材料 `tab-v2-*.tex` 由 `PYTHONPATH=v2 .venv/bin/python -m src.reporting`
  幂等生成；改完稿件数字后需重跑 reporting 并重编译
  pdflatex → bibtex → pdflatex×2。
