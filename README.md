# QuantumAI-FTQC

**A three-layer benchmark and cross-distribution study for fault-tolerant quantum resource estimation.**

This repository contains the code, label pipelines, audit scripts and aggregate results behind the study
*"Structural Surrogates for Fault-Tolerant Resource Estimation: Generalization Boundaries,
Representation Adaptation, and Computational Applicability"*.
It is deliberately data-first: every number in the paper can be regenerated from the scripts here, and
every label is accompanied by the invariants used to check it.

## Two versions, one repository

| | V1 (`scripts/`, `results/evaluation/`) | V2 (`v2/`, current submission) |
| --- | --- | --- |
| Status | superseded, kept for provenance | **active**: this is what the manuscript reports |
| Metric | "MdAPE" that was actually a median log-ratio | MdAPE / MdALE / MdALE$_\text{clip}$ with a unified denominator |
| Cross-source T-count | 28.31% / 24.19% (log-ratio, mislabelled) | **raw22: 0.554 dex (≈3.6×)**; full28: 74.2% / 42.7% |
| Feature tiers | pooled | `raw22` (synthesis-free) and `full28` (post-decomposition) reported apart |

The V1 draft is deliberately **not** in this repository: its headline metric was mislabelled, and a
public code release should not ship a manuscript that a reader could cite for the wrong number. V1 code
and aggregate results stay, so every V1 figure remains traceable.
The only draft tracked here is `v2/paper/manuscript.tex` (18 pages), compiled from
`v2/paper/main_results.yaml`, which is itself generated from `v2/results/*/`.

```bash
cd v2/paper && pdflatex manuscript && bibtex manuscript && pdflatex manuscript && pdflatex manuscript
```

---

## What is here

| Layer | Content | Scale |
| --- | --- | --- |
| Circuit descriptors | 28 structural features per circuit (topology, gate counts, post-decomposition quantities) | 7,502 circuits, 192 algorithm labels, 2–60 qubits |
| Logical resources | T-count, T-depth, logical qubits from Clifford+T synthesis at three precisions | 22,506 records |
| Physical resources | Surface-code proxy over a 3 × 3 × 3 grid (epsilon, p, budget) | 202,554 records, all feasible |

Two public corpora are combined: **MQT Bench** (1,266 circuits on the training side, including 417 same-family
random-circuit instances at new seeds) and **QCircuitBench** (6,236 circuits, test-only cross-source
corpus). Labeling coverage is 98.0%; the 74 circuits with mid-circuit measurement and classical feedback
are excluded by definition because their T-count has no single value.

## Repository layout

```
scripts/            V1 pipeline: acquisition, labeling, features, models, audits, figures
v2/                 V2 pipeline and the current submission
  src/              metrics, models, reporting (ledger generator), feature definitions
  experiments/      EXP00-EXP15, one self-contained script per experiment
  scripts/          dataset builders (incl. the third-corpus bypass builder)
  configs/          frozen YAML configs (family-isolation ratios, conformal settings, timing grid)
  tests/            34 guard tests: tier definitions, split hygiene, manifest traceability
  results/          one directory per experiment: metrics, config, command, environment, SHA256SUMS
  paper/            manuscript.tex, references.bib, tables/, figures/, main_results.yaml (only draft in repo)
docs/               dataset card, stage report, Chinese README, migration notes, cross-check report
results/
  evaluation/       V1 aggregate metrics, statistical tests, ablations, distribution audits (CSV/JSON)
  figures/          figure 0 (four-protocol overview, vector PDF) + figures 1-7 as plotted in the paper
reproducibility/    SHA-256 manifest, dataset version record, environment freeze
requirements.txt    pinned environment (Python 3.12)
```

Raw circuits (1.9 GB) and derived parquet tables (186 MB) are **not** committed — see *Data* below.
V2 prediction-level artefacts (`predictions*.csv|parquet`, per-circuit top-$K$ dumps) are also ignored:
they are 759 MB of regenerable output, while the aggregate metrics, configs, manifests and
`SHA256SUMS` that back every table are committed (22 MB total).

## Install

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`pygridsynth` is required for labeling; `mqt-bench` is required only to (re)acquire the benchmark
circuits. Training uses scikit-learn's histogram gradient boosting, so no GPU is needed: the full
four-protocol sweep runs in under ten minutes on eight CPU cores.

## Data

The repository ships the code and the aggregate results, not the circuits. To rebuild the dataset:

```bash
python scripts/build_dataset.py        # acquire, parse, label: needs network access to the corpora
python scripts/qec_resources.py        # physical layer over the 27-point grid
python scripts/verify_labels.py        # four structural invariants
python scripts/check_eps_scaling.py    # physical scaling invariant
```

Acquisition writes `raw_data/circuits_manifest.parquet` and `raw_data/circuits/*.qasm|*.qpy`; labeling
writes `processed_data/*.parquet`. Both paths are git-ignored. The circuits themselves remain subject to
the licences of MQT Bench and QCircuitBench.

## Reproduce

```bash
bash scripts/reproduce_all.sh                # everything: labels -> models -> audits -> figures (~hours)
STAGE=verify bash scripts/reproduce_all.sh   # checks + audits only (~minutes)
```

The full path runs the four protocols (grouped, leave-one-algorithm-out, size extrapolation, cross-source)
over three model families, the two targeted-removal ablations, the feature-tier ablation, the zero-target
audit, the distribution-shift audit, the statistical tests and the figures.

## Headline numbers (V2, logical T-count)

Two feature tiers, never pooled. `raw22` is 22 descriptors computed **before** Clifford+$T$
decomposition and is the only tier that supports a synthesis-free claim; `full28` adds six
post-decomposition descriptors that already encode much of the label.

| Protocol | Tier | RF | HGB |
| --- | --- | --- | --- |
| Grouped, circuit-level 70/30 | full28 | 0.02% | 0.41% |
| Leave-one-algorithm-out, 32 folds | full28 | 1.83% | 1.98% |
| Scale extrapolation, ≤16 → >16 qubits | full28 | 6.22% | — |
| **Cross-source, MQT Bench → QCircuitBench** | **raw22** | **0.554 dex (unified, ≈3.6×)** | |
| Cross-source, MQT Bench → QCircuitBench | full28 | 74.20% (0.283 dex) | 42.70% (0.242 dex) |
| Third corpus QASMBench, MQT → QASMBench | raw22 | 496–514% | |
| Third corpus QASMBench, MQT → QASMBench | full28 | 5.2–6.4% | |

Three findings are worth reading before using these numbers:

1. **Synthesis-free transfer is weak, and the honest error bar is a family-level one.** The zero-shot
   cross-source boundary on `raw22` is 0.554 dex, but the family-cluster bootstrap spans
   0.057–0.937 dex (RF): cross-source error depends on which algorithm families the new corpus contains.
   An independent third corpus reproduces the failure (`raw22` MdAPE 496–514%), so this is a property of
   the descriptor set, not of one unlucky source pair.
2. **The apparent skill of `full28` is decomposition-derived.** Adding the six post-decomposition
   descriptors cuts cross-source error to 74.2%/42.7% and to 5.2–6.4% on the third corpus, but those
   descriptors are outputs of the pass being predicted. A scale-controlled nested ablation (EXP-12) shows
   that once qubits, gate count and depth are controlled, interaction-graph descriptors add no
   cross-source gain to any non-linear back-end (RF 0.422→0.478, HGB 0.486→0.555).
3. **Circuit-level disjointness does not guarantee family-level generalization.** Circuit-disjoint
   few-shot calibration reaches 10⁻² dex; with calibration and test families disjoint the same procedure
   returns to 0.64–0.74 dex (RF) and 0.68–0.72 dex (HGB), i.e. no better than zero shot. Any few-shot
   result on quantum-resource data must report its family overlap.

## V2 quickstart

```bash
PYTHONPATH=v2 .venv/bin/python -m src.reporting        # regenerate main_results.yaml + paper tables
.venv/bin/python v2/scripts/check_paper_numbers.py     # every headline number must trace to a frozen result
.venv/bin/python -m pytest v2/tests                    # 34 guard tests
PYTHONPATH=v2 .venv/bin/python v2/run_all.py --stage all   # full re-run (hours; needs the ignored data)
```

Each `v2/results/EXP*/` directory carries `metrics.json`, `config.yaml`, `command.txt`, `environment.txt`,
`input_manifest.json` and `SHA256SUMS`, so a single experiment can be re-run and hash-checked on its own.

Zeros are handled explicitly: targets are modeled as `log1p`, relative errors are only computed against
positive references, and the zero-T-count class is scored separately (V1 figures: F1 = 1.000
in-distribution, 0.987 cross-source for GBDT, against 0.034 for ridge). V2 replaces vanilla MdALE with
MdALE$_\text{clip}$ so that two models with different zero-prediction rates are scored on the same rows,
and reports the factor-of-10 failure rate $F_{10}$ and underestimation rate $U_{10}$ alongside it.

## Scope and limitations

The bullets below describe the V1 pipeline; V2 scope is stated in the manuscript's *Threats to validity*
and in `docs/DATASET_CARD.md`.

- Training is single-source (MQT Bench); QCircuitBench is never used for fitting.
- The physical layer is an analytic surface-code proxy with stated calibration constants
  (`A = 0.03`, `p_th = 1e-2`, 15-patch factories, 1 µs cycle). It is not a layout-aware compiler and its
  absolute numbers should not be compared with a full-stack estimator without re-deriving the assumptions.
- Protocol A is repeated over five seeds; B–D use deterministic splits. Stability for B–D is
  reported separately as five 80%-subsample repeats (results/evaluation/repeated_runs_summary.json),
  a different estimand from the headline single-split numbers.
- The boosted backend is scikit-learn's histogram GBDT rather than native XGBoost (no libomp on the
  development machine); backend identity is recorded per run and never mixed.
- Adaptive circuits whose cost depends on measurement outcomes are out of scope by construction.

V2 additions on the same corpus: family-isolation splitting over 20 seeds, a scale-controlled nested
ablation, group-conformal intervals with reported widths, measured fit-time break-even, top-$K$ selection
regret, and a third source (QASMBench, 73 circuits / 50 families) written to a separate table set so the
frozen V2 tables stay byte-identical.

## Reproducibility record

`reproducibility/MANIFEST.sha256` hashes the label tables, aggregate metrics, figures and scripts;
`DATASET_VERSION.json` records the dataset composition and the configuration grid; `ENVIRONMENT.txt`
records the exact library versions. Regenerate all three with `scripts/build_repro_manifest.py`.
Runtime timings (`*_timing.csv`) and `_`-prefixed intermediate shards are excluded from the manifest,
so that a rerun with identical numbers produces an identical manifest.

## Documentation

- [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md) — provenance, inclusion rules, label definitions
- [`docs/STAGE1_REPORT.md`](docs/STAGE1_REPORT.md) — stage-one experiments and open gaps
- [`docs/XCHECK_INDEPENDENT_SYNTHESIS.md`](docs/XCHECK_INDEPENDENT_SYNTHESIS.md) — independent synthesizer cross-check
- [`docs/README.zh-CN.md`](docs/README.zh-CN.md) — Chinese overview of the same pipeline

## License

Apache License 2.0 — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). The patent grant and the
attribution requirements of that licence are intentional: this repository implements surface-code
accounting and synthesis-based labeling, both of which touch patented and patent-pending methods in the
field. If a permissive, minimal-attribution licence is required instead, MIT is the drop-in substitute.

The circuit corpora referenced here (MQT Bench, QCircuitBench) are **not** redistributed with this code
and remain under their own licences and citation requirements.

## Contact

Issues and reproducibility questions are welcome through the issue tracker of this repository.
