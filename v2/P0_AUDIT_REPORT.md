# P0 可复现性审计报告（回应外部模拟审稿意见）

- 日期：2026-11-23
- 审计对象：v2 冻结产物（`v2/results/EXP0{01..05}_*_20261110/`），不改动冻结数据
- 复跑脚本：`v2/scripts/p0_audit.py`（自包含，只读冻结 CSV/Parquet 与 manifest）
- 产物目录：`v2/results/P0_audit_v2_20261123/`（`metrics.json`、`crosssrc_recompute.csv`、`grouped_dedup.csv`、`feature_correlation.csv`、`hash_groups.csv`）
- 基准事实：`v2/paper/main_results.yaml`；指标定义 `v2/src/metrics.py`；特征分层 `v2/src/common.py`

## 0. 总结论

审稿人提出的五项 P0 核查中：

| # | 审稿人疑点 | 审计判定 | 关键证据 |
|---|-----------|---------|---------|
| A | 7,502 电路是否有效去重 | **部分成立**：circuit_id 唯一；19 个重复 hash 组全部来自同一来源同一算法家族，跨源零重叠 | 7,502 唯一电路；399 行 / 19 组；跨源 hash 组 = 0 |
| B | 130/380 hash 重叠是否污染跨源结论 | **跨源结论不受污染；组内近零数字被重复电路抬高** | crosssrc 测试集 6,236 电路，hash 落入训练集 = 0；两源算法家族交集 = 0；grouped 去重后 MdAPE 升至 0.47–1.21% |
| C | 头条数字能否从原始预测重算 | **成立（逐行复算完全一致）** | 2.46M 行 predictions 逐模型重算，五模型 MdAPE/MdALE/F10/U10 与冻结值一致 |
| F | 0.554 dex 能否复算 | **成立** | 75 次 raw22 zero-shot 运行均值 0.553977，与 YAML 0.5539774203 完全一致 |
| E | raw22 是否含标签泄漏 | **边际视角未见直接泄漏；多变量证据尚未补齐** | 22 特征对 log T-count 的 |Spearman| 均 < 0.08；无特征精确等于标签；但 rz_count_orig 在 QCB 内源 Pearson 0.78，且尚未跑特征消融 / permutation importance |
| G | K=1 break-even 是否含完整成本 | **疑点成立**：训练与推理是代理计时，未计部署/重训/预处理 | EXP-04 训练为 `X.T@X` 线性代数代理、按 1,000 电路摊销；推理为哑权重矩阵乘；真实 fit 1.40–1.60 s（EXP-01 记录） |

**总体判断**：跨源泛化头条（RF 74.2% / HGB 42.7% MdAPE，MdALE 0.283/0.242 dex；raw22 边界 0.554 dex）在冻结数据上可复现、不受跨源重复电路污染；但组内近零误差、few-shot 近零误差与 break-even 结论存在口径性乐观成分，需要按 §4  backlog 补实验或在稿件中降级表述。

---

## 1. 身份与去重（审计 A）

- manifest 7,654 行；特征表 7,502 个唯一电路（`circuit_id` 无重复）。
- 按规范化 hash 聚类：**19 个重复组、399 行**；全部 19 组来自 `MQT_Bench` 的 `randomcircuit`（同 n / 同种子参数的 r0…r20 参数变体）。
- **跨数据源 hash 组 = 0**：没有任何一组同时出现在 MQT 与 QCircuitBench。
- 算法家族层面：MQT 36 个家族、QCB 160 个家族，**交集 = 0**。

判定：数据集不是"按电路 id 去重后即无近重复"，重复仅局限于单一来源的随机电路族；跨源协议在电路 hash 与算法家族两个层面都已隔离。

## 2. 协议级重叠（审计 B）

| 协议 | 测试电路 | hash 落入训练集 | 说明 |
|------|---------|----------------|------|
| crosssrc（train MQT / test QCB） | 6,236 | **0** | 无电路级、无家族级重叠 |
| grouped seed 42 | 380 | 130 | 重叠全部为 MQT randomcircuit |
| grouped seed 123 / 2026 / 2027 / 2028 | 380 | 120 / 115 / 106 / 111 | 同上 |

- 审稿人引用的 130/380（34.2%）是 **grouped（语内）协议** seed 42 的数字，不是 crosssrc 数字。
- 去重重算（审计 D，见 §3）证明重复电路确实抬高了语内近零误差；但 crosssrc 协议本身不携带该偏差。

## 3. 头条结果逐行复算（审计 C、D、F）

### 3.1 crosssrc 逐模型复算（T-count，n = 168,372 行/模型）

| 模型 | 指标 | 重算值 | 冻结值 | 一致 |
|------|------|-------:|-------:|:--:|
| RF | MdAPE (%) | 74.2001 | 74.2001 | ✓ |
| RF | MdALE (dex) | 0.2831 | 0.2831 | ✓ |
| RF | F10 | 0.2909 | 0.2909 | ✓ |
| RF | U10 | 0.0000 | 0.0000 | ✓ |
| HGB | MdAPE (%) | 42.7026 | 42.7026 | ✓ |
| HGB | MdALE (dex) | 0.2419 | 0.2419 | ✓ |
| HGB | F10 | 0.1946 | 0.1946 | ✓ |
| HGB | U10 | 0.0000 | 0.0000 | ✓ |
| ridge | MdALE | 2.8234 | 2.8234 | ✓ |
| xgb | MdALE | 0.3493 | 0.3493 | ✓ |
| mlp_gpu | MdALE / U10 | 1.5876 / 0.219 | 1.5876 / 0.219 | ✓ |

零预测率：RF 15.03%、HGB 8.04%、ridge 0.25%、xgb 0.43%、mlp 1.51%。

### 3.2 grouped 协议去重前后对照（审计 D）

剔除 hash 重叠测试电路后（每 seed 保留 250–274 / 380）：

| 模型 | 指标 | 原始 5 seed 均值 | 去重后区间 | 去重后均值 |
|------|------|----------------:|-----------:|-----------:|
| RF | MdAPE | 0.019% | 0.47–0.83% | 0.60% |
| HGB | MdAPE | 0.411% | 0.95–1.21% | 1.09% |
| RF | MdALE_clip | 0.0001 | 0.0020–0.0036 | 0.0026 |
| HGB | MdALE_clip | 0.0018 | 0.0041–0.0052 | 0.0047 |

- 重复电路确实使语内头条偏乐观；去重后语内误差仍比 crosssrc 低一个数量级以上，"语内近确定性、跨源失效"的定性方向成立。
- 原稿"去重后仅 0.24%/0.40%"的数字与审计不符，已改为上表区间（见 §5 稿件修订）。

### 3.3 0.554 边界复算（审计 F）

- EXP-03 raw22 zero-shot，75 次运行（5 seed × 3 模型）：MdALE_clip 均值 **0.553977**、中位数 0.548602。
- YAML 头条 0.5539774203252836，**完全一致**。

## 4. 特征泄漏审计（审计 E，已由 EXP-07 更正）

> **勘误（2026-11-23）**：本报告初版 E 组的边际相关系数由 `p0_audit.py` 计算时存在索引对齐 bug——`x[mask]` 保留原索引，而 `pd.Series(y[mask])` 使用新 RangeIndex，pandas 按索引对齐后得到近于 0 的伪相关。该批 |ρ|<0.08 的结论作废。更正后的单变量与多变量证据见 EXP-07（`EXP07_feature_audit_v2_20261123/`）。

更正后的证据（电路级聚合标签，n=6,434；配置级正样本 173,718 行）：

- **规模类结构特征与 T-count 边际相关强**：gate_count ρ=0.95、circuit_depth 0.85、two_qubit_gates 0.85、depth_per_qubit 0.84、interaction_edges 0.82、degree_mean 0.82、num_qubits 0.75、cx_count 0.75、rz_count_orig 0.82（电路级）。这是"电路越大 T 门越多"的自然尺度相关，不等于标签泄漏。
- **原始 T 族计数特征不直接携带标签**：`t_count_orig / tdg_count_orig / ccx_count_orig` 与标签精确相等比例 0%，Spearman ≈ −0.07 / −0.02 / −0.03；EXP-07 permutation importance 中这三个特征 + rz_count_orig 的重要性为 0.0000，模型不依赖它们预测跨源 T-count。
- 多变量检验（EXP-07）：leave-one-group-out 消融中，去掉 gate_counts 使 hgb MdALE_clip 0.549→1.260，去掉 structure_graph →0.997，去掉 config →0.778；去掉 rotation_counts 几乎无变化（rf 反而略降）。permutation importance 最高为 depth_per_qubit +0.343，其次 num_qubits/depth/gate_count +0.054。
- post-decomp6 六特征与标签强相关（ρ 0.78–0.88），按既定口径作为 decomposition-aware 上界层单独报告，不混入 raw22。

**仍未覆盖**：标签随综合精度（epsilon）变化的影响评估；新算法家族 OOD 上的特征稳定性（部分由 EXP-06/EXP-10 覆盖）。

## 5. 成本核算审计（审计 G）

### 5.1 EXP-04 实测中位阶段耗时（每电路）

| 管线 | 阶段 | 中位秒数 |
|------|------|---------:|
| C surrogate raw | parse | 0.00435 |
| C surrogate raw | raw feature | 0.01369 |
| C surrogate raw | inference × K | 0.000804 |
| C surrogate full | transpile | 0.00543 |
| C surrogate full | decompose | 0.08763 |
| A full | decompose | 0.08763 |

### 5.2 已确认的口径缺口（审稿人 #6 成立）

- **训练时间是代理**：EXP-04 用一次 `(X.T @ X)` 线性代数代理计时，再除以 1,000 个摊销电路；不是真实 `fit_seconds`。
- **推理是代理**：哑权重矩阵乘，不是训练后模型的 `predict()` 调用；属于下界估计。
- **未计入**：模型加载/部署、每个新程序重新训练、特征工程之外的数据预处理。
- 真实拟合时间（EXP-01 crosssrc，按模型中位）：RF 1.395 s、HGB 1.595 s、xgb 0.702 s、mlp 1.415 s、ridge 0.102 s；真实推理（整测试集）RF 0.328 s、HGB 0.477 s。
- 结论：现有 "raw surrogate vs full FTRE break-even K=1" 建立在训练可跨程序摊销的假设上；若每个新程序必须重训，K=1 结论不成立。稿件必须显式标注该假设，并补充按真实 fit 时间重算的 break-even 敏感性区间。

## 6. 对审稿八点的处置状态

| 审稿点 | 状态 | 依据 / 待办 |
|--------|------|------------|
| ① 跨数据集泄漏 | **跨源部分已澄清；语内部分已量化** | B：crosssrc 零 hash、零家族重叠；D：语内去重数字已给出。P1：补家族隔离的 few-shot 实验 |
| ② MdALE / MdALEclip 混用 | **部分已修** | 已补 runtime floor f=1e-9；表题标注 full28 tier；待办：正文每处数字标注特征层 + 指标类型（positive-subset vs unified denominator） |
| ③ few-shot 家族泄漏 | **未排除，属 P1 新实验** | 当前仅 circuit-level disjoint；需按 algorithm family 隔离 calibration/test，并扩 calibration ratio ∈ {0, 0.1, 0.5, 1, 2, 5, 10, 20%}、≥10 seed |
| ④ raw22 标签泄漏 | **边际证据通过；多变量证据待补** | E：边际相关表；P1：消融 + permutation importance + 家族分层相关；披露 QCB rz 0.78 |
| ⑤ 物理层低估风险 | **未做，属 P2** | 现有 U10=0.287 为最差配置；需预测区间覆盖率、conformal 保守上界 |
| ⑥ break-even 完整成本 | **疑点成立，稿件需降级表述** | G：代理计时与未计成本已列明；P2：用真实 fit/predict 时间重算成本模型与敏感性区间 |
| ⑦ 文献 / Related Work | **未改** | bib 27 条、稿件仅引用 13 条，14 条未引用；需按四主题重构并补足 FTRE / 编译 / ML 预测 / OOD / 代理模型脉络，明确与 MQT Predictor 的差异 |
| ⑧ 图表与 ACM 元数据 | **未改** | Fig.1 需拆 MdAPE / MdALE / log-ratio 三 panel；Fig.2 图例与图注基线不一致；投稿状态需移除预填 DOI / Volume / Issue / Article / Date |

## 7. 本轮已落入稿件的修订（对应审计证据）

1. §Leakage audit：划分口径 80/20 → **70/30**（`test_size=0.3`，380/1266）。
2. §Metrics：runtime 连续目标 floor 明确为 **f=10⁻⁹ s**（原仅写"sub-unit"）。
3. Tab. `tab:cross`：表题标注 **full28 特征层**，并指向 §Adapt 的 raw22 单列结果。
4. §Cross-source：去重后语内 MdAPE 改为 **RF 0.47–0.83% / HGB 0.95–1.21%**（五 seed），删除与审计不符的 0.24%/0.40%；定性表述改为"重复电路抬高语内头条，但去重后仍远低于跨源"。

## 8. 待用户拍板的事项

- 是否启动 P1 新实验（家族隔离 split、多 ratio/多 seed few-shot、特征消融/permutation importance、新家族 OOD、bootstrap CI 入主表）；
- 是否启动 P2（conformal 区间、真实成本模型重算）；
- 篇幅是否从 8 页扩到 10–14 页以容纳重构后的 Related Work 与补充实验；
- 基金号、致谢对象、ORCID 待补（任务 #2）。

## 9. 复现命令

```bash
cd QuantumAI-Bench
QAIB_ROOT=$PWD PYTHONPATH=v2 .venv/bin/python v2/scripts/p0_audit.py
# 输出：v2/results/P0_audit_v2_20261123/
```
