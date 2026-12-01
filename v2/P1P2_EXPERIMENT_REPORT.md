# P1/P2 新实验报告（回应审稿意见 #1、#3、#4、#5、#6）

- 日期：2026-11-23
- 执行环境：本机 macOS，venv Python 3.12 / sklearn 1.9.1（xgboost、torch 在本机不可用；模型为 ridge / rf / hgb）
- 数据：全部只读 v2 冻结产物；新实验输出到独立 EXP06–EXP11 目录，未改写 EXP01–05 冻结结果
- 复跑入口：`QAIB_ROOT=$PWD PYTHONPATH=v2 .venv/bin/python v2/experiments/exp0{6,7,8,9}_*.py`、`exp10_ood_ci.py`、`exp11_gap_closure.py`

## 0. 结论速览

| 审稿点 | 新实验 | 结论 |
|--------|--------|------|
| #3 few-shot 是否来自家族泄漏 | EXP-06 家族隔离 | **是**。家族隔离后 few-shot 不能稳定迁移：适配后均值误差不降反升；EXP-03 的近零误差来自同家族电路，不是跨源迁移 |
| #4 raw22 标签泄漏 | EXP-07 消融 + permutation | 规模类结构特征有强尺度相关（自然共变）；原始 T 族计数特征不被模型使用、不等于标签；未发现直接标签泄漏 |
| #5 物理层低估风险 | EXP-08 共形预测 | 90% 区间覆盖率 0.89–0.92；保守上界把物理量子比特 U10 压到 0.000–0.0003；runtime 上界代价极大（中位 2.2–20×，p90 可达数千倍） |
| #6 break-even 完整成本 | EXP-09 真实成本模型 | 用真实 fit 时间替换代理后，每程序重训（N=1）时树模型相对全流程 break-even 推迟到 K=17–19，相对复用基线 B 在 K≤150 内不回本；训练可跨 ≥100 程序摊销时才回到 K=1 |
| #1/#8 OOD 与区间 | EXP-10 | 跨源头条附带电路簇 bootstrap 95% CI；LOSO 家族留出中位误差作为语内 OOD 参照 |
| 遗留三缺口 | EXP-11 | 标签侧 ε 敏感性已量化；共形区间扩展到 ridge/rf 并在全新 QCB 语料复核（五模型覆盖率 0.884–0.954，物理比特树模型 0.94–1.07 dex）；ridge 高 ε 档 runtime 误差恶化已记录 |

## 1. EXP-06 家族隔离 few-shot（审稿 #3）

**产物**：`v2/results/EXP06_family_isolation_v2_20261123/`
`family_isolation_metrics.csv`（549 runs）、`family_split_audit.csv`、`per_family_metrics.csv`、`circuit_disjoint_baseline_exp03.csv`、校准曲线图。

### 1.1 协议

- 源：MQT_Bench（34,182 行 / 1,266 电路）；目标：QCircuitBench（168,372 行 / 6,236 电路 / 84 个粗家族）。
- 每个 seed 先按**粗家族**（剥离 `_n<digits>` 后缀，grover_n11…n14 合并为 grover）把目标语料分成测试家族与校准家族；校准电路只能取自校准家族。
- 10 个 seed；ratio ∈ {0, 0.1%, 0.5%, 1%, 2%, 5%, 10%, 20%}；方法 zero_shot / target_only / target_augmentation / mixed_source；模型 ridge / rf / hgb；raw22 层。
- 审计：10 个 seed 的测试/校准家族交集 **全部为 0**（`family_overlap=0`）。

### 1.2 结果（MdALE_clip，raw22，10 seed 均值 / 中位数 / 标准差）

| 方法 | 模型 | 均值 | 中位数 | 最好单跑 |
|------|------|-----:|-------:|---------:|
| zero_shot | hgb | 0.534 | 0.549 | — |
| zero_shot | rf | 0.429 | 0.418 | — |
| zero_shot | ridge | 2.743 | 2.940 | — |
| target_augmentation | hgb | 0.706 | 0.710 | 0.186 |
| target_augmentation | rf | 0.744 | 0.492 | 0.141 |
| mixed_source | hgb | 0.748 | 0.665 | 0.163 |
| mixed_source | rf | 0.649 | 0.477 | 0.175 |
| target_only | hgb | 1.459 | 0.662 | 0.169 |
| target_only | rf | 1.345 | 0.671 | 0.163 |

对照冻结 EXP-03（电路级隔离、家族共享）raw22：zero-shot hgb 0.5486 / rf 0.4175；适配后 hgb 0.005–0.031、rf ≈0.0000、target_only 0.0002–0.0009。

### 1.3 判定

- 两种协议的 zero-shot 几乎一致（hgb 0.549 vs 0.534；rf 0.418 vs 0.429），说明对照公平。
- 家族隔离后：**适配均值没有低于 zero-shot**（hgb 适配 0.71 vs 零样本 0.53；rf 0.65–0.74 vs 0.43），seed 方差很大；最好单跑 0.14–0.19 只出现在个别有利划分上，不构成稳定迁移证据。
- EXP-03 中 1% 校准即近零误差，在家族隔离下消失 → 近零结果是**同家族结构泄漏**，不是 few-shot 跨源迁移。稿件应把 EXP-03 近零数字明确标注为"语内/同家族确定性"，并以 EXP-06 作为诚实迁移边界。
- 遗留：target_only 在小池家族上不稳定（仅 3 个 seed 满足 ≥50 校准电路）；校准家族规模与目标家族规模不匹配是部分高方差来源。

## 2. EXP-07 特征消融与 permutation importance（审稿 #4）

**产物**：`v2/results/EXP07_feature_audit_v2_20261123/`
`feature_correlation.csv`、`per_family_correlation.csv`（53 家族 / 839 行）、`ablation_table.csv`、`permutation_importance.csv`（22 特征 ×5 次重排）。

### 2.1 边际相关（更正后口径）

- 规模/结构特征与 T-count 强正相关：gate_count ρ=0.95、circuit_depth 0.85、two_qubit_gates 0.85、depth_per_qubit 0.84、interaction_edges 0.82、degree_mean 0.82、num_qubits 0.75、cx_count 0.75、rz_count_orig 0.82（电路级）。属电路规模的自然共变，非标签反推。
- 原始 T 族计数 `t_count_orig / tdg_count_orig / ccx_count_orig`：与标签精确相等 0%，Spearman −0.07 / −0.02 / −0.03。
- post-decomp6 与标签 ρ 0.78–0.88，保持上界层单列。

### 2.2 Leave-one-group-out 消融（crosssrc，MdALE_clip）

| 去掉的特征组 | hgb | Δ vs 基线 | rf | Δ vs 基线 |
|--------------|----:|----------:|---:|----------:|
| raw22 基线 | 0.549 | — | 0.418 | — |
| gate_counts | 1.260 | +0.712 | 0.633 | +0.215 |
| structure_graph | 0.997 | +0.449 | 0.480 | +0.063 |
| config（ε/p/budget） | 0.778 | +0.230 | 0.387 | −0.030 |
| rotation_counts | 0.636 | +0.087 | 0.355 | −0.063 |
| post_decomposition | 0.549 | 0.000 | 0.418 | 0.000 |

（post_decomp 组不在 raw22 基线内，该行为空操作，仅作分层记录。）

### 2.3 Permutation importance（hgb，跨源测试集，基线 0.549）

- 最高：depth_per_qubit +0.343；num_qubits / circuit_depth / gate_count +0.054；cx_count +0.007。
- `t_count_orig / tdg_count_orig / ccx_count_orig / rz_count_orig` 重要性 **0.0000**：模型跨源预测不依赖这些原始门计数。

### 2.4 判定

- 未发现 raw22 直接反推标签的特征；模型依赖的是规模/图结构与配置变量。
- 保留两点披露：① rz_count_orig 在 QCB 内源与标签同向性强（Pearson 0.78）；② 规模特征强相关意味着模型可能主要外推电路大小，而非综合后的 T -count——这与跨源误差偏高一致。

## 3. EXP-08 共形预测区间与保守上界（审稿 #5）

**产物**：`v2/results/EXP08_conformal_v2_20261123/conformal_intervals.csv`。

- 基于冻结 EXP-05 hgb 预测；按 circuit_id 50/50 划分校准/评估（电路不相交）；log1p 空间 split conformal，名义覆盖率 90%。

| 层 | 划分 | 目标 | 覆盖率 | 中位区间宽 (dex) | 点预测 U10 | 上界 U10 | 中位 上界/真值 |
|----|------|------|-------:|----------------:|-----------:|---------:|---------------:|
| full28 | grouped | physical_qubits | 0.909 | 0.153 | 0.000 | 0.000 | 1.19× |
| raw22 | grouped | physical_qubits | 0.890 | 0.390 | 0.002 | 0.0003 | 1.56× |
| full28 | heldout-config | physical_qubits | 0.898 | 0.740 | 0.000 | 0.000 | 2.27× |
| raw22 | heldout-config | physical_qubits | 0.900 | 0.744 | 0.000 | 0.000 | 2.18× |
| full28 | grouped | runtime_seconds | 0.911 | 7.13 | 0.149 | 0.000 | 2.20×（p90 322×） |
| raw22 | heldout-config | runtime_seconds | 0.899 | 8.39 | 0.159 | 0.000 | 20.4×（p90 6,882×） |

判定与边界：

- 物理量子比特：共形上界把因子 10 低估率压到接近 0，grouped 划分上界中位 1.19–1.56×，代价可控；配置外推划分上界 2.18–2.27×。
- runtime：标签是解析公式、点预测本身偏差大，共形区间宽达 7–8.4 dex，保守上界代价极高，不建议用 surrogate 上界做 runtime 容量规划。
- **口径限制**：校准/评估电路都来自 EXP-05 原测试划分（模型未在其上训练），但不是全新 holdout，覆盖率可能略乐观；区间在 log1p 空间构造，近零 runtime 的 dex 宽度被放大。

### 3.1 五后端补充回放（GPU 补充目录）

**产物**：`v2/results/EXP08_conformal_gpu_v2_20261125/conformal_intervals.csv`（40 组 = 5 后端 × 2 层 × 2 划分 × 2 目标）。

- 同一 group-conformal 协议（circuit_id 不相交，cal_fraction 0.5，seed 42，alpha 0.10）在冻结 EXP-05 划分上回放 ridge/RF/HGB/XGBoost/CUDA MLP；HGB 行与冻结 EXP-08 逐项零差异复现。
- 物理量子比特中位区间宽（dex）：RF 0.395–0.921、XGBoost 0.444–1.001、HGB 0.474–1.012、MLP 1.124–1.321、ridge 1.925–2.110；各后端保守上界 U10 均为 0.000。
- runtime：树/提升/MLP 区间宽 7.6–8.6 dex；RF 在 grouped 划分近零残差使中位宽降至 0.32 dex。中位上界/真值：ridge 209–219×（最保守），HGB 5.0–34.0×，XGBoost 4.3–34.0×，MLP 12.1–22.4×，RF 1.4–34.1×。

## 4. EXP-09 真实成本模型与 break-even 敏感性（审稿 #6）

**产物**：`v2/results/EXP09_cost_real_v2_20261123/`
`real_model_times.csv`、`real_cost_times.csv`、`real_break_even.csv`。

### 4.1 真实模型时间（EXP-01 crosssrc，T-count，中位）

| 模型 | fit (s) | 预测总量 (s) | 测试行 | 单行推理 (s) |
|------|--------:|-------------:|-------:|-------------:|
| ridge | 0.102 | 0.150 | 168,372 | 8.9e-7 |
| xgb | 0.702 | 0.237 | 168,372 | 1.4e-6 |
| rf | 1.395 | 0.328 | 168,372 | 1.9e-6 |
| mlp_gpu | 1.415 | 0.081 | 168,372 | 4.8e-7 |
| hgb | 1.595 | 0.477 | 168,372 | 2.8e-6 |

### 4.2 Break-even K（最小配置数；K≤150 内不回本记 none）

| 模型 | N=1（每程序重训）vs A | N=1 vs B | N=10 vs A | N=100/1000 vs A | N=100/1000 vs B |
|------|----------------------:|---------:|----------:|----------------:|----------------:|
| ridge | 2 | none | 1 | 1 | 1 |
| xgb | 9 | none | 1 | 1 | 1 |
| rf | 17 | none | 2 | 1 | 1 |
| mlp_gpu | 17 | none | 2 | 1 | 1 |
| hgb | 19 | none | none | 1 | 1 |

- A_full = K×(分解+记账)；B_reuse = 1×分解 + K×记账；C surrogate = 解析特征 + T_train/N + K×推理。
- 判定：EXP-04 代理计时给出的"raw surrogate K=1 即回本"成立的前提是**训练可跨 ≥100 个程序摊销**。若每个新程序重训，树模型要到 K=17–19 才相对全流程回本；相对分解复用基线 B，K≤150 内不回本。
- 未计：模型加载/部署、特征工程之外的预处理；单行推理由整测试集预测时间均摊，含一次性开销，属近似。

## 5. EXP-10 OOD 参照与 bootstrap 区间（审稿 #1 配套）

**产物**：`v2/results/EXP10_ood_ci_v2_20261123/ood_ci_summary.csv`。

跨源 T-count 头条 + 电路簇 bootstrap 95% CI（2000 次重采样）：

| 模型 | MdAPE (%) [CI] | MdALE_clip [CI] | F10 [CI] |
|------|---------------:|----------------:|---------:|
| hgb | 42.70 [42.70, 74.79] | 0.242 [0.242, 0.360] | 0.195 [0.189, 0.200] |
| rf | 74.20 [33.05, 96.39] | 0.283 [0.124, 0.343] | 0.291 [0.282, 0.299] |
| xgb | 123.51 [41.11, 208.85] | 0.349 [0.180, 0.490] | 0.373 [0.364, 0.382] |
| ridge | 66,490.6 [同左] | 2.823 [同左] | 0.963 [0.959, 0.968] |
| mlp_gpu | 1,485.98 [1,045.84, 2,007.57] | 1.587 [1.587, 1.588] | 0.736 [0.728, 0.744] |

LOSO（32 个算法家族留出，中位数）：rf MdAPE 1.83% / MdALE_clip 0.008；hgb 1.98% / 0.009；xgb 9.15% / 0.040；ridge 92.18% / 0.794；mlp 67.68% / 0.407。

注：部分 CI 下界等于点估计，是簇重采样下中位数退化所致，已在表中保留原始区间。

## 6. EXP-11 三项遗留缺口闭合

**产物**：`v2/results/EXP11_gap_closure_v2_20261123/`；常量 α=0.10、校准折 50%、seed=42。

### 6.1 标签侧 synthesis-ε 敏感性

标签 parquet 按 `(circuit_id, p, budget, factory_id)` 在三个 ε 变体
{1e-9, 1e-6, 1e-3} 上对齐（7,502 电路，368,320/368,422/368,458 行）：

| ε 变体 | 中位 runtime (s) | 中位物理比特 | 中位 code distance |
|--------|-----------------:|-------------:|-------------------:|
| 1e-9 | 0.0263 | 9,234 | 13 |
| 1e-6 | 0.0181 | 8,788 | 13 |
| 1e-3 | 0.0092 | 6,750 | 11 |

ε=1e-3 / 1e-9 同组对比（368,320 组）：runtime 比值中位 0.395（q25 0.048 / q75 1.0，58.5% 组 <0.9×）；物理比特比值中位 1.000（q25 0.600 / q75 1.0，42.0% <0.9×）。即放松合成精度主要压缩 runtime，物理比特变化不一致。

模型侧误差（ridge/rf 在带 ε 标签的网格上重拟合）：物理比特误差跨 ε 稳定；ridge runtime 在 ε=1e-3 档显著恶化（MdALEclip 4.48–4.56，U10 0.58–0.59，F10 0.61–0.65；1e-9 档 1.25–1.36，1e-6 档 0.96–1.31）；rf runtime 各档稳定（grouped≈0，heldout≈0.135）。冻结 EXP-05 的 HGB 预测未带 ε 标签，无法回溯 per-ε HGB 误差，此限制已写入稿件 caveat。

### 6.2 共形网格扩展：ridge / rf（冻结折）

16 组（2 tier × 2 split × 2 target × 2 model），覆盖率 0.885–0.924：

- 物理比特：ridge 区间宽 0.96–1.22 dex、上界/真值中位 2.87–3.53×；rf grouped 0.055–0.318 dex、heldout 0.776–0.807 dex，上界 U10 ≤0.0015。
- runtime：ridge 宽 ≈9.0–9.1 dex、上界/真值中位 110–129×；rf grouped 很窄（0.024–0.057 dex），但 heldout-config 宽 8.39 dex、中位 20.1–20.2×。

此层仍基于 EXP-05 冻结标签，不是全新 holdout。

### 6.3 跨源全新语料共形复核

模型在 MQT 上训练，QCB 电路从未参与训练；每模型 3,118 校准 / 3,118 评估电路、84,186 行/半，10 组（5 模型 × 2 目标）：

| 目标 | 模型 | 覆盖率 | 区间宽 (dex) | 上界 U10 | 上界/真值中位 |
|------|------|-------:|-------------:|---------:|--------------:|
| T-count | hgb | 0.948 | 2.565 | 0.000 | 26.2× |
| T-count | rf | 0.884 | 2.719 | 0.000 | 28.8× |
| T-count | xgb | 0.907 | 2.562 | 0.000 | 34.9× |
| T-count | mlp | 0.954 | 7.443 | 0.000 | 1.05×10⁵ |
| T-count | ridge | 0.933 | 9.074 | 0.000 | 2.29×10⁷ |
| 物理比特 | hgb | 0.903 | 0.936 | 0.000 | 4.84× |
| 物理比特 | rf | 0.902 | 1.074 | 0.000 | 5.68× |
| 物理比特 | xgb | 0.900 | 0.969 | 0.000 | 5.40× |
| 物理比特 | mlp | 0.902 | 2.047 | 0.000 | 30.8× |
| 物理比特 | ridge | 0.907 | 9.710 | 0.000 | 5.54×10⁸ |

结论：全新语料上覆盖率仍接近名义值，树模型（hgb/rf/xgb）物理比特区间 0.94–1.07 dex；ridge 区间在两目标上都过宽、上界倍数极大，与跨源点估计结论一致。

## 7. 对稿件的落地清单（待执行）

1. **Few-shot 段落**：用 EXP-06 替换/补充 EXP-03 表述——近零 few-shot 限定为同家族语内现象；诚实迁移边界以家族隔离均值为准（hgb/rf 适配 ≈0.65–0.75 MdALE_clip）。
2. **特征章节**：补 EXP-07 消融与 permutation 表；披露 rz_count_orig 的 QCB 内源相关；明确规模相关 ≠ 标签泄漏。
3. **物理层可靠性**：补 EXP-08 共形区间表；物理量子比特可附上界，runtime 不建议用上界做规划；写入校准集口径限制。
4. **成本章节**：break-even 改为双假设表述（摊销 N≥100 → K=1；每程序重训 → 树模型 K=17–19，对 B 不回本）；披露真实 fit 时间与代理计时差异。
5. **主表附 CI**：跨源头条接入 EXP-10 bootstrap 区间；LOSO 作为语内 OOD 参照列。
6. ~~遗留未做：epsilon 敏感性；全新 holdout 共形复核；rf/ridge 共形覆盖~~（EXP-11 已闭合，见 §6）；遗留表述分层：冻结折网格 vs 全新语料复核，稿件 §9 已区分两层口径。

## 9. EXP-12 规模控制结构增量（2026-11-25，P1-2 续）

**产物**：`v2/results/EXP12_scale_control_v2_20261125/`
`incremental_metrics.csv`、`family_metrics.csv`（84 家族 × 5 变体 × 3 模型）、
`bootstrap_ci.csv`（200 次电路簇重采样）、`predictions.parquet`。

### 9.1 协议

- 冻结 crosssrc 划分（train MQT 34,182 行 / test QCB 168,372 行，逻辑 $T$-count），
  同一 seed=0、同一后端超参；嵌套特征集：
  M0=num_qubits；M1=+gate_count+circuit_depth；M2=+交互图描述符；
  M3=+门类型分布；M4=+旋转计数 + 三配置变量（完整 raw22+config）。
- 本地后端 ridge / rf / hgb；xgb / mlp_gpu 由 GPU 宿主补充
  （`EXP12_scale_control_gpu_v2_20261125`，RTX 4080，torch 2.12.1+cu130，
  xgboost 3.4.1）；共享后端跨主机复现到机器精度（最大差 3.4e-12）。

### 9.2 结果（MdALE_clip）

| 变体 | 新增块 | Ridge | RF | HGB | XGB | MLP |
|------|--------|------:|---:|----:|----:|----:|
| M0 | qubits | 2.430 | 2.284 | 2.314 | 2.290 | 2.278 |
| M1 | gate count, depth | 1.983 | 0.422 | 0.486 | 0.523 | 1.671 |
| M2 | interaction graph | 1.589 | 0.478 | 0.555 | 0.544 | 1.897 |
| M3 | gate-type distribution | 2.054 | 0.477 | 0.848 | 0.787 | 1.104 |
| M4 | rotation counts + config | 2.823 | 0.406 | 0.549 | 0.677 | 1.179 |

头条 M2$-$M1：Ridge $-0.394$，RF $+0.056$，HGB $+0.069$，XGB $+0.021$，
MLP $+0.226$。

### 9.3 判定

- 控制 qubits、门数、深度后，图描述符只改善 Ridge；其余四个后端
  RF/HGB/XGB/MLP 的 M2 均不低于 M1（+0.056/+0.069/+0.021/+0.226）：
  图特征在很大程度上是在重述电路规模，没有带来独立的可迁移跨源增益。
- 门类型统计（M3）进一步伤害 HGB（0.848）与 XGB（0.787），RF 持平；
  完整 M4 的 HGB 与冻结 EXP-07 基线 0.549 精确一致，RF 0.406 接近冻结
  0.418，XGB 0.677、MLP 1.179，作为 sanity check。
- 限制：报告的是点估计差值；未做配对差值 bootstrap 显著性检验；MdALE_clip
  为中位数口径，簇重采样区间偏窄。

## 10. EXP-14 Top-K 配置选择回归（2026-11-25，五后端回放）

**产物**：`v2/results/EXP14_topk_regret_v2_20261125/`
`topk_regret_circuit.csv`（逐电路）、`topk_regret_summary.csv`（160 行：
2 tier × 2 split × 2 target × 5 model × 4 K）、`bootstrap_ci.csv`（80 行，
n_boot=100）、`metrics.json`、`input_manifest.json`、`SHA256SUMS`。输入为冻结
`EXP05_sensitivity_v2_20261110/sensitivity_predictions.csv`（1,037,728 行，
HGB）加上 GPU 补充目录 `EXP05_sensitivity_gpu_v2_20261125/`
`supplement_predictions.parquet`（5,188,640 行，ridge/rf/hgb/xgb/mlp_gpu）。

### 10.1 协议

- 回放冻结 EXP-05 HGB 预测，并合并在**同一冻结划分**上回补的 GPU 后端
  （ridge/rf/hgb/xgb/mlp_gpu）；按 `circuit_id` 分配置池，池内按预测值与
  真实值分别排序。K∈{1,3,5,10}；overlap@K、ratio@K、excess@K=ratio−1、
  Hit@1、池内 Spearman。聚合按 tier×split×target×model×K 给中位数/均值、
  excess p90、Hit@1 率、Spearman 中位数；bootstrap 仅对 K=1 的
  excess_1/overlap_1 按 `circuit_id` 簇重采样（n_boot=100，seed=0）。
- 物理层 floor：physical_qubits=1.0，runtime_seconds=1e-9。

### 10.2 结果（physical_qubits，Hit@1 / Spearman 在 K=1，overlap/excess 在 K=10）

| Tier | Split | Model | Hit@1 | Spearman | Overlap@10 | Excess mean | Excess p90 |
|------|-------|--------|------:|---------:|-----------:|------------:|-----------:|
| full28 | grouped (815) | Ridge | 0.838 | 0.958 | 0.615 | 0.136 | 0.305 |
| full28 | grouped (815) | RF | 0.670 | 0.999 | 0.793 | 0.007 | 0.000 |
| full28 | grouped (815) | HGB | 0.640 | 0.995 | 0.739 | 0.018 | 0.050 |
| full28 | grouped (815) | XGB | 0.602 | 0.995 | 0.731 | 0.017 | 0.046 |
| full28 | grouped (815) | MLP | 0.703 | 0.990 | 0.694 | 0.049 | 0.117 |
| full28 | held-out (2715) | Ridge | 0.846 | 0.969 | 0.736 | 0.102 | 0.175 |
| full28 | held-out (2715) | RF | 0.850 | 0.946 | 0.806 | 0.092 | 0.175 |
| full28 | held-out (2715) | HGB | 0.680 | 0.955 | 0.801 | 0.067 | 0.140 |
| full28 | held-out (2715) | XGB | 0.747 | 0.951 | 0.809 | 0.067 | 0.140 |
| full28 | held-out (2715) | MLP | 0.687 | 0.988 | 0.749 | 0.090 | 0.165 |
| raw22 | grouped (815) | Ridge | 0.838 | 0.958 | 0.615 | 0.136 | 0.305 |
| raw22 | grouped (815) | RF | 0.620 | 0.998 | 0.752 | 0.029 | 0.000 |
| raw22 | grouped (815) | HGB | 0.607 | 0.994 | 0.728 | 0.026 | 0.071 |
| raw22 | grouped (815) | XGB | 0.563 | 0.995 | 0.722 | 0.025 | 0.070 |
| raw22 | grouped (815) | MLP | 0.652 | 0.991 | 0.692 | 0.048 | 0.128 |
| raw22 | held-out (2715) | Ridge | 0.846 | 0.969 | 0.736 | 0.102 | 0.175 |
| raw22 | held-out (2715) | RF | 0.720 | 0.946 | 0.794 | 0.090 | 0.175 |
| raw22 | held-out (2715) | HGB | 0.660 | 0.956 | 0.785 | 0.067 | 0.140 |
| raw22 | held-out (2715) | XGB | 0.678 | 0.955 | 0.785 | 0.067 | 0.140 |
| raw22 | held-out (2715) | MLP | 0.683 | 0.990 | 0.768 | 0.077 | 0.165 |

runtime_seconds 尾部在所有后端上都更宽：HGB K=10 平均 excess 0.358
（full28 grouped）、0.438–0.457（raw22 held-out/grouped）；Ridge grouped
0.602–0.623；MLP p90 最高 1.867；RF runtime excess@10 不超过 0.043。

### 10.3 判定与限制

- 树/提升/MLP 池内排名相关性高（Spearman 中位 0.946–0.999），但单优配置
  仅 0.563–0.850 与 oracle 一致；Hit@1 排名不转移为 top-K 稳定性：Ridge
  Hit@1 最高（0.838–0.846），grouped overlap@10 却跌到 0.615、p90 0.305；
  RF/HGB/XGB grouped excess@10 ≤0.029（RF p90 0.000）。qubits 中位数选择回归
  近零，均值/p90 暴露尾部。
- **限制**：补充后端在同一冻结 EXP-05 划分上回补；补充缺失时回放退回冻结
  HGB 预测。补充 ridge/rf/hgb 指标级精确复现冻结 EXP-05（指标最大绝对差
  0.0）；行级复现仅作参考——冻结 CSV 无 epsilon 列，合并键未含 epsilon，行级
  相对差被近零分母放大，Spearman 0.9877。配置池跨 epsilon 变体而冻结 CSV 无
  epsilon 列，选中候选无法回溯到具体 epsilon；runtime 为解析标签非实测；
  K=1 中位数 bootstrap 区间在边界退化到点区间，故以 Hit@1、均值 excess 与
  p90 为主要选择可靠性口径。

## 11. 复现命令

```bash
cd QuantumAI-Bench
QAIB_ROOT=$PWD PYTHONPATH=v2 .venv/bin/python v2/experiments/exp06_family_isolation.py
QAIB_ROOT=$PWD PYTHONPATH=v2 .venv/bin/python v2/experiments/exp07_feature_audit.py
QAIB_ROOT=$PWD PYTHONPATH=v2 .venv/bin/python v2/experiments/exp08_conformal.py
QAIB_ROOT=$PWD PYTHONPATH=v2 .venv/bin/python v2/experiments/exp09_cost_real.py
QAIB_ROOT=$PWD PYTHONPATH=v2 .venv/bin/python v2/experiments/exp10_ood_ci.py
QAIB_ROOT=$PWD PYTHONPATH=v2 .venv/bin/python v2/experiments/exp11_gap_closure.py
QAIB_ROOT=$PWD PYTHONPATH=v2 QAIB_N_BOOT=200 .venv/bin/python v2/experiments/exp12_scale_control.py
# EXP-05 physical-layer back-end supplement (requires GPU torch/xgboost host)
QAIB_ROOT=$PWD PYTHONPATH=v2 python v2/experiments/exp05_supplement_predictions.py
QAIB_ROOT=$PWD PYTHONPATH=v2 QAIB_N_BOOT=100 .venv/bin/python v2/experiments/exp14_topk_regret.py
QAIB_ROOT=$PWD PYTHONPATH=v2 .venv/bin/python v2/experiments/exp08_conformal_supplement.py
```

### 打包复现包

```bash
.venv/bin/python v2/scripts/build_artifact_zip.py            # 代码 + 台账 + 聚合结果
.venv/bin/python v2/scripts/build_artifact_zip.py --dry-run   # 仅列出收录/排除清单
```

逐行预测中间件（`*predictions*.csv/parquet`、`topk_regret_circuit.csv`、网格重训导出）、venv、原始/加工语料、日志与缓存不入库；聚合指标、台账、图表、稿件源码与编译 PDF、冻结审计清单入库。产物为目录同级的 `QuantumAI-Bench-20261125-artifact.zip`（491 个文件，约 11.6 MB），哈希以打包后 `shasum -a 256` 为准。
