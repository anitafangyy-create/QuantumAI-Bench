# QuantumAI-Bench V2.0 — TQC submission experiment package

This directory is **additive**. Everything under `../scripts`, `../processed_data`,
`../raw_data`, `../results`, `../paper` is frozen V1.0 and is never written by
V2 code. The frozen state is recorded in `V1_FREEZE_MANIFEST.sha256`
(one SHA-256 per V1 file, generated on the GPU host at setup time).

## Design contract

| Rule | Implementation |
|---|---|
| No V1 result is overwritten | all outputs go to `v2/results/<EXPERIMENT_ID>/` |
| Unique experiment ID | `EXPnn_<tag>_v2_YYYYMMDD` |
| Every run is self-describing | `config.yaml`, `command.txt`, `environment.txt`, `input_manifest.json`, `metrics.json`, `logs.txt`, `SHA256SUMS` |
| No number without provenance | `src/reporting.py` generates `paper/main_results.yaml`; nulls mean "experiment not run", never a guessed value |
| Circuit-level statistical unit | every split and bootstrap groups on `circuit_id` |
| No premature conclusions | canonicalisation, few-shot and break-even verdicts are computed from results, never hard-coded |

## Experiment packages

| ID | Runner | Question |
|---|---|---|
| EXP-00 | `experiments/exp00_audit.py` | Are V1 data, splits and labels trustworthy? Produces `artifact_inventory.csv` (A/B/C/D/E migration map). |
| EXP-01 | `experiments/exp01_metrics.py` | MdAPE vs MdALE vs F10; two-stage zero model; 2,000× circuit-cluster bootstrap. |
| EXP-02 | `experiments/exp02_canonicalisation.py` | Does transpiling both corpora to `{rz,sx,x,cx}` reduce drift and improve transfer? C0–C3 with statevector validation. |
| EXP-03 | `experiments/exp03_adaptation.py` | How much labelled target data is needed? r∈{0,1,5,10,20%} × 5 seeds, frozen test set. |
| EXP-04 | `experiments/exp04_cost.py` | Is there an observed break-even for the surrogate? Real per-stage timing, three pipelines. |
| EXP-05 | `experiments/exp05_sensitivity.py` | Are physical predictions robust to p, error budget and factory assumptions? |
| EXP-05 supplement | `experiments/exp05_supplement_predictions.py` | Back-fill ridge/RF/HGB/XGBoost/CUDA MLP physical-layer predictions on the identical frozen EXP-05 partition (GPU host). |
| EXP-06 | `experiments/exp06_family_isolation.py` | Family-disjoint few-shot: zero family overlap across seeds; does adaptation survive isolation? |
| EXP-07 | `experiments/exp07_feature_audit.py` | Leave-one-group-out ablation and held-out permutation importance on `raw22`. |
| EXP-08 | `experiments/exp08_conformal.py` | Group-conformal intervals on disjoint circuits, coverage and conservative upper bounds. |
| EXP-08 supplement | `experiments/exp08_conformal_supplement.py` | Replay the identical group-conformal protocol over ridge/RF/HGB/XGBoost/CUDA MLP predictions from the EXP-05 GPU supplement on the frozen partition (GPU host). |
| EXP-09 | `experiments/exp09_cost_real.py` | Real fit-time break-even, split by baseline and surrogate; training amortisation condition. |
| EXP-10 | `experiments/exp10_ood_ci.py` | Precise-key circuit-cluster and family bootstrap CIs; LOSO family-holdout OOD reference. |
| EXP-11 | `experiments/exp11_gap_closure.py` | Epsilon label sensitivity, ridge/rf grid conformal, fresh-corpus calibrated conformal. |
| EXP-12 | `experiments/exp12_scale_control.py` | Nested scale-controlled structural ablation M0–M4; graph gain after controlling qubits/gates/depth. |
| EXP-14 | `experiments/exp14_topk_regret.py` | Top-K configuration selection regret replay across the frozen EXP-05 HGB predictions and the GPU supplement back-ends: overlap, excess, Hit@1, within-pool rank correlation. |

## Running on the GPU host

```bash
PY=/root/autodl-tmp/qenv/bin/python
bash v2/scripts/run_all.sh audit        # EXP-00
bash v2/scripts/run_all.sh baseline     # EXP-00 + EXP-01
bash v2/scripts/run_all.sh experiments  # EXP-02..05
bash v2/scripts/run_all.sh extended    # EXP-05 supplement, EXP-06..12, EXP-08 supplement, EXP-14
bash v2/scripts/run_all.sh reporting    # LaTeX tables + figures + number validation
bash v2/scripts/run_all.sh all          # everything
# or one experiment only:
$PY v2/run_all.py --only EXP02_canonicalisation
```

`mlp_gpu` in `src/models.py` is a torch MLP that trains on CUDA when available;
all tree/ridge baselines are CPU-bound. The GPU is therefore used only where
it is actually applicable — this is reported honestly rather than inflated.

## Metric definitions (EXP-01)

```
MdAPE = 100 * median(|y_pred - y_true| / y_true)         over y_true > 0
MdALE         = median(|log10(y_pred) - log10(y_true)|)   over y_true>0 & y_pred>0
MdALE-clipped = same, with truth/prediction floored at f  over ALL y_true>0
F10           = fraction with y_pred/y_true > 10 or < 0.1 over y_true > 0
U10           = fraction with y_pred < y_true / 10
```

`f` is target-scale dependent: `f=1` for integer counts (T-count, physical
qubits), `f=1e-9` for `runtime_seconds` (O(1e-6..1e-3) s). Using `f=1` on a
sub-unit continuous target clips truth and prediction to the same value and
produces a spurious zero error; `all_metrics` takes `clipped_floor` and writes
it into every result row.

V1's `mdape_pct` was `100*median(|log10(y_pred/y_true)|)` — a log-ratio, not a
percentage error. V2 keeps it as `v1_log_ratio_median_pct` for continuity but
no longer calls it MdAPE.

**`MdALE` is subset-dependent**: it excludes rows where the model predicted
zero, so two variants with different `zero_prediction_rate` are scored on
different samples. Every cross-variant verdict in `src/reporting.py` therefore
uses `mdale_clipped` together with `F10`, and reports
`positive_target_coverage` explicitly. In EXP-02 the C0→C1 comparison was
found non-comparable for exactly this reason.

## Backend caveat

V1's `xgb` column came from macOS where xgboost cannot load `libomp`, so V1 fell
back to sklearn `HistGradientBoosting`. On this Linux GPU host real XGBoost is
installed. V2 exposes both explicitly: `hgb` = V1-comparable backend, `xgb` =
genuine XGBoost. Numbers from the two backends must never be mixed.

## Feature tiers (EXP-03 / EXP-05)

`raw22` contains only the 22 synthesis-free descriptors. `full28` adds six
post-decomposition descriptors (`n_clifford_rz`, `n_nonclifford_rz`,
`t_count_clifford_part`, `t_depth_structural`, `clifford_ops_after_ct`,
`cx_after_ct`) that are derived from the same Clifford+T synthesis as the
label and therefore encode much of it. A near-zero error in `full28` is a
descriptor→label sanity check, **not** evidence of transfer or of a useful
surrogate (those six features cost as much as the label itself). Both tiers
are always reported side by side.

## Methodology corrections applied on 2026-11-10

1. **Metric denominator** — added `mdale_clipped` / F10-based verdicts after
   discovering that EXP-02's raw `MdALE` "improvement" was partly an artefact
   of 35% of positive targets being predicted as zero and excluded.
2. **Feature-tier separation** — EXP-03 and EXP-05 now run `raw22` and
   `full28` separately; previously the near-perfect few-shot result came from
   label-encoding descriptors.
3. **EXP-04 decomposition cost** — the first run enumerated RZ angles on raw
   QASM, where MQT Bench has almost none, and measured 6e-5 s per circuit.
   V1 generates labels *after* transpiling to `{rz,sx,x,cx}`, so EXP-04 now
   times that transpile and decomposes the canonical circuit; the measured
   median is ~0.67 s, consistent with the paper's ~0.6 CPU s. The first run's
   cost numbers are superseded and must not be quoted.
4. **Bootstrap rate statistic** — F10 bootstrap confidence intervals now use
   the mean of 0/1 indicators, not their median.
5. **Target-scale-aware clipped floor (EXP-05)** — the first EXP-05 rerun
   reported `MdALE-clipped = 0.0000` for every `runtime_seconds` model. The
   cause was a floor of 1 applied to a target of order 1e-6 s, which clipped
   both truth and prediction to 1. EXP-05 now passes `clipped_floor=1e-9` for
   runtime and records the floor in `sensitivity_metrics.csv` / `metrics.json`.
   Those earlier runtime numbers are superseded and must not be quoted.

## Known limits (stated, not hidden)

- Statevector semantic validation is limited to ≤10 qubits; larger circuits are
  reported as `skipped_qubits`, never claimed as validated.
- The six post-decomposition descriptors are treated as basis-invariant and
  reused from V1 in C2/C3.
- The 8-patch factory is a parametric sensitivity variant, not a published
  distillation protocol.
- `runtime_seconds` in EXP-05 is an analytic quantity
  (`rounds_total x code_distance x cycle_time`), not measured hardware time.
  Near-zero error on it checks internal consistency of a formula, not
  generalisation; the held-out-configuration `physical_qubits` error is the
  informative figure.
- `K=500` in EXP-04 is a repeated batch workload, not 500 independent physical
  configurations (only 150 legal independent configurations exist).
- EXP-04 synthesises at most 48 distinct non-Clifford angles per circuit; the
  number of truncated circuits is recorded in `metrics.json`, and the measured
  decomposition cost is therefore an explicit **lower bound**. Circuits whose
  canonical form has no non-Clifford RZ (frequent in QCircuitBench) genuinely
  require no gridsynth work, so their decomposition cost is near zero — this
  is reported, not averaged away.
- EXP-04 must run **alone**: concurrent jobs would contaminate wall-clock
  timing. Run it before or after the other experiments, never in parallel.

## V2 Results Summary (generated 2026-11-11)

Headline numbers (all from `paper/main_results.yaml` / `results/V2_REPORTING.json`):

| Question | Result |
|---|---|
| Dataset (EXP-00) | 7,502 circuits · 192 algorithms · 22,506 logical · 202,554 physical records; 127-file artifact inventory; 130 hash-overlapping test circuits disclosed |
| Cross-source boundary (EXP-01) | MdAPE 74.20% (RF) / 42.70% (GBDT); MdALE 0.283 / 0.242 dex; within-corpus MdAPE < 0.5% (determinism, not memorisation) |
| Canonicalisation (EXP-02) | gate-basis KS 0.856→0.618; MdALE-clipped C2→C3 0.866→0.399; F10 0.446→0.294 (comparable denominator) |
| Few-shot (EXP-03) | zero-shot raw22 MdALE = **0.554 dex** is the honest boundary; few-shot collapses to within-corpus determinism (1e-14–1e-2 dex) — NOT transfer |
| Cost break-even (EXP-04) | raw surrogate vs A_full K=1, vs B_reuse K=1; full surrogate vs A_full K=10, vs B_reuse none; 150 legal configs |
| Physical sensitivity (EXP-05) | 50 configs; worst U10 = 0.287; runtime now uses sub-unit floor (HGB 0.05–0.15 dex, Ridge 1.6–2.0 dex); GPU supplement adds XGB (qubits 0.015–0.259, runtime 0.042–0.149 dex) and MLP (qubits 0.055–0.104, runtime 0.431–0.712 dex) |
| Conformal intervals (EXP-08) | 90% group-conformal, disjoint-circuit calibration; GPU supplement replays all five back-ends (40 groups): qubit interval width ridge 1.93–2.11, MLP 1.12–1.32, HGB/XGB/RF 0.40–1.01 dex; all back-ends drive upper-bound U10 to 0.000; runtime ridge bound 209–219×, others ≤ 34× |

**V1 correction:** the previously quoted cross-source 28.31% / 24.19% was a median
absolute *log-ratio*, not a percentage error. The correct MdAPE is 74.20% /
42.70% (RF / GBDT). The paper (`paper/manuscript.tex`) uses the corrected
definitions throughout; `validation_problems` in `V2_REPORTING.json` is empty.

**Positioning:** the surrogate is a *proxy* complementary to Qualtran, Azure QRE,
and AutoQuREO — useful for screening many error-correcting-code configurations of
one program, not for transferring accuracy between independently generated corpora.

## Reproducibility artifact bundle

`scripts/build_artifact_zip.py` packages the submission bundle: source code,
configs, ledgers (`main_results.yaml`, `V2_REPORTING.json`), aggregate metric
CSVs, figures, the compiled manuscript and frozen audit manifests. It excludes
virtual environments, raw/processed corpora, run logs, caches, and row-level
prediction intermediates (`*predictions*.csv/parquet`, `topk_regret_circuit.csv`,
grid-refit dumps), which are regenerable from the scripts:

```bash
.venv/bin/python v2/scripts/build_artifact_zip.py            # writes sibling .zip
.venv/bin/python v2/scripts/build_artifact_zip.py --dry-run # list included/excluded
```
