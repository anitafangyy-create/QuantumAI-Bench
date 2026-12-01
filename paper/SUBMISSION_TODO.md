# 投稿前待办清单（Submission TODO）

> 本清单是唯一保留 `PENDING` / `FIX` 标记的地方。`manuscript.tex` 与 `manuscript.pdf`
> 已清理为匿名双盲的投稿级正文，不再出现待办字样。
> 修订日期：2026-11-10。

## PENDING（必须由作者提供，AI 不得编造）

| 编号 | 事项 | 说明 |
|---|---|---|
| PENDING-1 | 作者名单、单位、通讯作者、ORCID | 当前 `\author{Anonymous Author(s)}`，仅适用于双盲；非双盲期刊需替换 |
| PENDING-2 | 目标期刊 / 会议 | 决定页数上限、参考文献格式（当前 `plain`）、是否需 LaTeX 模板、是否需双栏 |
| PENDING-3 | 致谢与基金信息 | 双盲版已省略，录用后恢复 |
| PENDING-4 | CRediT 作者贡献声明 | `\section*{Author Contributions}` 目前是通用占位，需按实际分工填写 |
| PENDING-5 | 利益冲突 / 伦理声明 | 当前为 "no competing interests"，需作者确认后再投稿 |
| PENDING-6 | 双盲自查 | 检查 PDF 元数据、图内文字、文件路径、自引措辞是否泄露身份 |

## FIX（可做但不影响本次结论的增强项）

| 编号 | 事项 | 当前状态 |
|---|---|---|
| FIX-1 | 算法级交叉核验（Qualtran / Azure QRE） | **未做**。现有核验为实现级：4 个结构不变量、ε 渐近斜率、两套独立 gridsynth 实现的 1,500 组角度对比。论文 §4.4 与 §8 已明确写出这一缺口，未作夸大 |
| FIX-2 | 补充图改为矢量 | `fig0_protocol_overview.pdf` 已是矢量；`fig1`–`fig7` 仍为 300–600 DPI PNG。若目标期刊要求矢量图，需从 `make_figures.py` 导出 PDF |
| FIX-3 | 按目标期刊适配附录 A | 当前是通用「Reproducibility and Reporting Checklist」；NeurIPS / ICML / ICLR 需换成官方 16 项表，ICLR 另需 LLM 使用披露 |
| FIX-4 | 标题表述 | 现为问句式，与 README 一致。备选陈述式：*Structure-Only Surrogates Do Not Transfer Across Quantum Circuit Corpora* |
| FIX-5 | 外部工具版本核对 | 引用文献已核实到 2026-11-10；若投稿周期跨越新版 Qualtran / QRE / trasyn，需复核表述 |

## 本轮已完成（可核验）

- **专业写作工具**：安装并调用「AI顶会论文写作」「科学论文写作审计」「学术论文写作与润色」三个技能；按叙事/五句摘要/方法论式 Related Work/逐实验 claim/投稿清单规范重写全文。
- **最新文献**：检索至 2026 年，参考文献从 20 条扩到 27 条；修正 MQT Predictor 的旧 arXiv 标题与发表信息（现为 ACM TQC 6(1):10, 2025）；补充 Qualtran、Azure QRE、AutoQuREO (2026)、trasyn (ASPLOS'26)、magic state cultivation、data leakage、OOD survey 等。
- **引用审计**：`scientific-writing/scripts/bib_audit.py` 结果为 `pass: true`，27 条目 / 27 个被引 key / 0 悬空 / 0 未引用 / 0 重复。LaTeX 编译 0 未定义引用。
- **新实验（消除一个过强论断）**：`scripts/dedup_sensitivity.py` 三种重复控制变体。原稿称「同源高精度只是近重复插值」；实测去重后 RF 误差 0.0094% → 0.2282%（24.2×），GBDT 0.1870% → 0.3981%（2.1×），但**仍 <0.5%**。论文已改为「同源是近乎确定性的描述符→标签映射，不能当作泛化证据，也不能全盘归因于记忆」。
- **新主图**：`scripts/make_figure0.py` 生成四协议总览矢量图，作为正文 Figure 1。
- **投稿要素**：匿名作者块、Keywords、Data and Code Availability、Author Contributions、Competing Interests、Ethics and Broader Impact、附录 A 报告清单、附录 B 七张补充图（图注已改为自包含）。
- **复现接入**：`reproduce_all.sh` 第 7/8 步现含去重敏感性与主图；新增产物纳入 SHA-256 清单。

## 数字溯源

| 正文位置 | 来源文件 |
|---|---|
| 表 1 四协议 MdAPE | `results/evaluation/metrics_raw_v8.csv` |
| 表 2 去重敏感性 | `results/evaluation/dedup_sensitivity.{csv,json}` |
| 表 3 特征分层 | `results/evaluation/feature_ablation.csv` |
| 表 4 分布偏移 | `results/evaluation/shift_audit.csv` |
| 重抽样区间 | `results/evaluation/repeated_runs_summary.json` |
| 数据集口径 | `results/evaluation/dataset_stats.json` |
| 标签自检 | `results/evaluation/label_checks.json` |
| 独立合成器核验 | `results/evaluation/xcheck_summary.json` |
| 图 1 总览 | `results/figures/fig0_protocol_overview.pdf` |
