"""EXP-10: OOD family holdout + bootstrap CI summary (P1-3 / P0-2).

Reads the frozen EXP-01 outputs and assembles one supplementary table that
pairs cross-source headline estimates with their bootstrap 95% CIs, and reports
the leave-one-algorithm-out (LOSO) family-holdout medians as the in-corpus
OOD reference. No refitting is performed here.

CI mapping (P0-2 fix): the frozen EXP-01 bootstrap covers ONLY the
cross-source logical T-count protocol. CIs are matched on
``protocol + model + metric`` and are attached to a summary row only when
``protocol == crosssrc`` and ``target == logical_t_count``; every other
protocol, target, and metric receives NaN instead of inheriting a copied
cross-source T-count interval.

Two bootstrap clusterings are reported for cross-source T-count:
  * circuit bootstrap: resample ``circuit_id`` clusters (circuit-level
    uncertainty);
  * family bootstrap: resample coarse algorithm-family labels (generalization
    to unseen families). Each bootstrap sample recomputes the metric over the
    resampled family clusters; the metric is not a per-row error copied into
    the CI.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import V2RES, Experiment, exp_id
from src import metrics as M

EXP01 = V2RES / "EXP01_metric_audit_v2_20261110"
N_BOOT = 2000
SEED = 42
METRICS = ["mdape_pct", "mdale_clipped", "f10_rate"]
FAMILY_RE = re.compile(r"_n\d+$")


def family_bootstrap(fr: pd.DataFrame) -> pd.DataFrame:
    """Family-cluster bootstrap CIs for cross-source logical T-count."""
    d = fr[(fr.protocol == "crosssrc") & (fr.target == "logical_t_count")].copy()
    d["family_coarse"] = d.algorithm.str.replace(FAMILY_RE, "", regex=True)
    fn = {"mdape_pct": M.mdape, "mdale_clipped": M.mdale_clipped,
          "f10_rate": M.factor_of_10_error_rate}
    rows = []
    for model, g in d.groupby("model"):
        families = g.family_coarse.unique()
        if len(families) < 2:
            for metric in METRICS:
                rows.append({"protocol": "crosssrc", "target": "logical_t_count",
                             "model": model, "metric": metric, "n_boot": N_BOOT,
                             "cluster": "algorithm_family", "seed": SEED,
                             "estimate": np.nan, "ci_lower": np.nan,
                             "ci_upper": np.nan, "n_families": len(families)})
            continue
        for metric in METRICS:
            def _m(sub, _fn=fn[metric]):
                return _fn(sub.y_true.to_numpy(dtype=float),
                           sub.y_pred.to_numpy(dtype=float))
            lo, med, hi = M.cluster_bootstrap(g, _m, n_boot=N_BOOT, seed=SEED,
                                             cluster_col="family_coarse")
            rows.append({"protocol": "crosssrc", "target": "logical_t_count",
                         "model": model, "metric": metric, "n_boot": N_BOOT,
                         "cluster": "algorithm_family", "seed": SEED,
                         "estimate": med, "ci_lower": lo, "ci_upper": hi,
                         "n_families": int(len(families))})
    return pd.DataFrame(rows)


def main():
    inputs = [EXP01 / "metrics_by_protocol.csv", EXP01 / "bootstrap_ci.csv",
              EXP01 / "predictions_all.parquet"]
    ex = Experiment(exp_id("EXP10", "ood_ci"),
                    {"stage": "EXP-10", "seed": SEED, "n_boot": N_BOOT,
                     "ci_scope": "crosssrc logical_t_count only"},
                    inputs=inputs)
    metrics = pd.read_csv(EXP01 / "metrics_by_protocol.csv")
    boot = pd.read_csv(EXP01 / "bootstrap_ci.csv")
    preds = pd.read_parquet(EXP01 / "predictions_all.parquet")
    fam = family_bootstrap(preds)

    rows = []
    for _, r in metrics.iterrows():
        rec = {"protocol": r.protocol, "target": r.target, "model": r.model,
               "n_samples": r.n_samples, "n_folds": r.n_folds,
               "mdape_pct": r.mdape_pct, "mdale": r.mdale,
               "mdale_clipped": r.mdale_clipped, "f10_rate": r.f10_rate,
               "u10_rate": r.u10_rate, "zero_prediction_rate": r.zero_prediction_rate}
        ci_scope = (r.protocol == "crosssrc" and r.target == "logical_t_count")
        for metric in METRICS:
            hit = boot[(boot.protocol == r.protocol)
                       & (boot.model == r.model)
                       & (boot.metric == metric)]
            if ci_scope and len(hit) == 1:
                h = hit.iloc[0]
                rec[f"{metric}_ci_lower"] = float(h.ci_lower)
                rec[f"{metric}_ci_upper"] = float(h.ci_upper)
                rec[f"{metric}_n_boot"] = int(h.n_boot)
                rec[f"{metric}_cluster"] = h.cluster
                rec[f"{metric}_seed"] = SEED
            else:
                rec[f"{metric}_ci_lower"] = np.nan
                rec[f"{metric}_ci_upper"] = np.nan
                rec[f"{metric}_n_boot"] = np.nan
                rec[f"{metric}_cluster"] = np.nan
                rec[f"{metric}_seed"] = np.nan

            fhit = fam[(fam.protocol == r.protocol) & (fam.model == r.model)
                       & (fam.metric == metric)]
            if ci_scope and len(fhit) == 1:
                fh = fhit.iloc[0]
                rec[f"{metric}_family_ci_lower"] = float(fh.ci_lower)
                rec[f"{metric}_family_ci_upper"] = float(fh.ci_upper)
                rec[f"{metric}_family_cluster"] = fh.cluster
            else:
                rec[f"{metric}_family_ci_lower"] = np.nan
                rec[f"{metric}_family_ci_upper"] = np.nan
                rec[f"{metric}_family_cluster"] = np.nan
        rows.append(rec)
    out = pd.DataFrame(rows)
    ex.table(out, "ood_ci_summary.csv")
    ex.table(fam, "family_bootstrap_ci.csv")

    loso = out[out.protocol == "loso"]
    cross = out[(out.protocol == "crosssrc") & (out.target == "logical_t_count")]
    ex.save_metrics(
        n_protocols=int(out.protocol.nunique()),
        n_boot=N_BOOT, seed=SEED,
        ci_scope="circuit bootstrap attached only to crosssrc logical_t_count; "
                 "family bootstrap resamples coarse algorithm-family labels",
        crosssrc_headlines=cross.to_dict("records"),
        loso_family_holdout=loso.to_dict("records"),
        note=("LOSO medians aggregate 32 held-out algorithm folds; the reported "
              "value is the median over folds, not a pooled fit. Circuit-cluster "
              "and family-cluster bootstrap CIs each use 2000 replicates, seed "
              f"{SEED}. CIs are not copied across protocols, targets, or "
              "metrics; unsupported cells are NaN."))
    ex.finalize()
    print("\n=== CROSS-SOURCE WITH 95% CI (T-count) ===")
    print(cross[["model", "mdape_pct", "mdape_pct_ci_lower", "mdape_pct_ci_upper",
                 "mdale_clipped", "mdale_clipped_ci_lower",
                 "mdale_clipped_ci_upper"]].round(4).to_string(index=False))
    print("\n=== FAMILY BOOTSTRAP CIs ===")
    print(fam.round(4).to_string(index=False))
    print("\n=== LOSO FAMILY HOLDOUT (median over folds) ===")
    print(loso[["model", "mdape_pct", "mdale_clipped", "f10_rate"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
