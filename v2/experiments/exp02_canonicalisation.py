"""EXP-02: canonicalise both corpora to a common gate basis, verify semantics,
recompute raw descriptors, and run the C0-C3 cross-source comparison.

C0 original features                      (V1 raw tier)
C1 canonical features                     (new)
C2 original + post-decomposition features (V1 full tier / headline)
C3 canonical + post-decomposition features(new)

No claim about improvement is made until the results are computed.
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.canonicalisation import BASIS, drift_diagnostics, process_one
from src.common import (CONFIG_FEATURES, EXTERNAL_SOURCE, Experiment,
                        POST_DECOMP_FEATURES, RAW_FEATURES, ROOT, STRUCT_FEATURES,
                        exp_id, load_config, load_v1, merge_v1, rebase, v1_inputs)
from src import metrics as M
from src.models import fit_predict, to_resource_space


def _task(row):
    p = rebase(row.qasm_path)
    return (row.circuit_id, str(p) if p else "", row.source)


def canonicalise(feat, man, cfg, ex):
    mp = man.set_index("circuit_id")
    tasks = []
    missing = 0
    for cid in feat.circuit_id:
        if cid not in mp.index:
            missing += 1
            continue
        r = mp.loc[cid]
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]
        p = rebase(r.qasm_path)
        if p is None or not p.exists():
            missing += 1
            continue
        tasks.append((cid, str(p), str(r.source)))
    ex.log(f"canonicalisation tasks={len(tasks)} missing_qasm={missing}")
    limit = int(cfg.get("max_circuits", 0))
    if limit:
        # stratified: keep both sources represented
        a = [t for t in tasks if t[2] != EXTERNAL_SOURCE]
        b = [t for t in tasks if t[2] == EXTERNAL_SOURCE]
        import math
        na = min(len(a), max(1, int(limit * 0.2)))
        nb = min(len(b), limit - na)
        rng = np.random.default_rng(42)
        tasks = list(rng.choice(a, na, replace=False)) + list(rng.choice(b, nb, replace=False))
        ex.log(f"  limited to {len(tasks)} circuits (stratified) for this run")

    timeout = int(cfg.get("per_circuit_timeout_seconds", 30))
    workers = int(cfg.get("workers", 24))
    results = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(process_one, t, timeout): t for t in tasks}
        done = 0
        for fu in as_completed(futs):
            try:
                results.append(fu.result())
            except Exception as exc:
                cid = futs[fu][0]
                results.append({"log": {"circuit_id": cid,
                                        "source_dataset": futs[fu][2],
                                        "transpile_success": False,
                                        "error": f"worker:{type(exc).__name__}: {exc}"},
                                "features": {}, "semantic": {"circuit_id": cid}})
            done += 1
            if done % 500 == 0:
                ex.log(f"  canonicalised {done}/{len(tasks)} ({time.time()-t0:.0f}s)")
    ex.log(f"canonicalisation finished in {time.time()-t0:.0f}s")

    log = pd.DataFrame([r["log"] for r in results])
    sem = pd.DataFrame([r["semantic"] for r in results])
    frows = [{"circuit_id": r["log"]["circuit_id"], **r["features"]} for r in results
             if r["features"]]
    cfeat = pd.DataFrame(frows).drop_duplicates("circuit_id")
    ex.table(log, "canonicalisation_log.csv")
    ex.table(sem, "semantic_validation.csv")
    cfeat.to_parquet(ex.dir / "canonical_circuits.parquet", index=False)
    ex.log(f"log={len(log)} semantic={len(sem)} canonical_features={len(cfeat)}")
    return log, sem, cfeat


def build_design(df, canon_feat, variant, ex):
    """Return (feature_columns, design_frame) for one C0-C3 variant.

    ``df`` has already been restricted to the common circuit set so that all
    four variants train/test on exactly the same circuits.
    """
    orig_raw = [c for c in RAW_FEATURES if c in df.columns]
    post = [c for c in POST_DECOMP_FEATURES if c in df.columns]
    cfgcols = [c for c in CONFIG_FEATURES if c in df.columns]
    if variant in ("C1", "C3"):
        cr = [c for c in orig_raw if c in canon_feat.columns]
        merged = df.merge(canon_feat[["circuit_id"] + cr], on="circuit_id",
                          how="left", suffixes=("", "_canon"))
        use_raw = [c + "_canon" for c in cr]
    else:
        merged = df
        use_raw = orig_raw
    cols = use_raw + (post if variant in ("C2", "C3") else []) + cfgcols
    return cols, merged


def run_groups(df, canon_feat, cfg, ex):
    models = cfg.get("models", ["ridge", "rf", "hgb", "xgb"])
    # Fairness: all four variants must use the identical circuit population.
    common = set(canon_feat.circuit_id) & set(df.circuit_id)
    df = df[df.circuit_id.isin(common)].copy()
    ex.log(f"common circuit set for C0-C3: {len(common)} circuits / {len(df)} rows")
    rows, drift_rows = [], []
    for variant in ("C0", "C1", "C2", "C3"):
        cols, d = build_design(df, canon_feat, variant, ex)
        if len(d) < 100:
            ex.log(f"  {variant}: too few rows, skipped")
            continue
        tr = d[d.source != EXTERNAL_SOURCE]
        te = d[d.source == EXTERNAL_SOURCE]
        ytr = tr.logical_t_count.to_numpy(dtype=float)
        yte = te.logical_t_count.to_numpy(dtype=float)
        # drift diagnostics on the descriptor tier used by this variant
        dsub = d.drop_duplicates("circuit_id")
        dr = drift_diagnostics(dsub, [c for c in cols if c not in CONFIG_FEATURES])
        dr["variant"] = variant
        drift_rows.append(dr)
        for model in models:
            r = fit_predict(tr[cols], ytr, te[cols], model, seed=0)
            yp = to_resource_space(r.y_pred_log, yte)
            rec = {"variant": variant, "model": model, "n_train": len(tr),
                   "n_test": len(te), "n_features": len(cols),
                   "fit_seconds": r.fit_seconds}
            rec.update(M.all_metrics(yte, yp))
            rows.append(rec)
        ex.log(f"  {variant}: {len(te)} test rows, {len(cols)} features, "
               f"top KS={dr.ks_stat.iloc[0]:.3f}")
    return pd.DataFrame(rows), pd.concat(drift_rows, ignore_index=True)


def figures(group_df, drift_df, log, ex):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not len(group_df):
        return
    piv = group_df.pivot_table(index="model", columns="variant", values="mdale")
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    piv.plot(kind="bar", ax=ax, width=0.8)
    ax.set_ylabel("cross-source MdALE (log10)")
    ax.set_title("Does gate-basis canonicalisation improve transfer? (measured, not assumed)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="variant", fontsize=8)
    fig.tight_layout()
    fig.savefig(ex.dir / "canonicalisation_mdale.png", dpi=200)
    plt.close(fig)

    top = drift_df[drift_df.variant.isin(["C0", "C1"])].groupby("variant").head(1)
    if len(top):
        fig, ax = plt.subplots(figsize=(7.2, 3.2))
        sub = drift_df[drift_df.variant.isin(["C0", "C1"])].pivot_table(
            index="feature", columns="variant", values="ks_stat")
        sub = sub.sort_values("C0", ascending=False).head(12)
        sub.plot(kind="barh", ax=ax)
        ax.set_xlabel("KS statistic (MQT vs QCircuitBench)")
        ax.set_title("Feature drift before vs after canonicalisation")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(ex.dir / "feature_drift_comparison.png", dpi=200)
        plt.close(fig)

    if "original_gate_count" in log.columns:
        ok = log[log.transpile_success == True]
        fig, ax = plt.subplots(figsize=(7.2, 3.0))
        ax.scatter(ok.original_gate_count, ok.canonical_gate_count, s=4, alpha=0.25)
        lim = max(ok.original_gate_count.max(), ok.canonical_gate_count.max()) * 1.05
        ax.plot([0, lim], [0, lim], "k--", lw=0.8)
        ax.set_xlabel("original gate count")
        ax.set_ylabel("canonical gate count")
        ax.set_title("Gate-count change under basis unification (optimization_level=0)")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(ex.dir / "gate_count_before_after.png", dpi=200)
        plt.close(fig)


def main():
    cfg = load_config("canonicalisation.yaml")
    ex = Experiment(exp_id("EXP02", "canonicalisation"),
                    {"config": cfg, "stage": "EXP-02", "basis": BASIS},
                    inputs=v1_inputs())
    ex.require_inputs()
    ex.log("EXP-02 start: gate-basis canonicalisation (compiler-level, not string rename)")
    feat, lab, ft, man = load_v1()
    df = merge_v1(feat, lab, ft)

    cache = ex.dir / "canonical_circuits.parquet"
    if cfg.get("reuse_cache", True) and cache.exists():
        log = pd.read_csv(ex.dir / "canonicalisation_log.csv")
        sem = pd.read_csv(ex.dir / "semantic_validation.csv")
        cfeat = pd.read_parquet(cache)
        ex.log(f"reused cached canonicalisation: {len(cfeat)} circuits")
    else:
        log, sem, cfeat = canonicalise(feat, man, cfg, ex)

    groups, drift = run_groups(df, cfeat, cfg, ex)
    ex.table(groups, "canonicalisation_metrics.csv")
    ex.table(drift, "feature_drift.csv")
    figures(groups, drift, log, ex)

    nsem = int(sem.validation_success.notna().sum()) if "validation_success" in sem else 0
    nok = int((sem.validation_success == True).sum()) if "validation_success" in sem else 0
    summary = {
        "n_tasks": int(len(log)),
        "transpile_success": int((log.transpile_success == True).sum()) if "transpile_success" in log else 0,
        "transpile_failed": int((log.transpile_success != True).sum()) if "transpile_success" in log else 0,
        "semantic_validation_attempted": nsem,
        "semantic_validation_passed": nok,
        "semantic_validation_failed": nsem - nok,
        "semantic_skipped_large_circuits": int((sem.validation_method == "skipped_qubits").sum())
        if "validation_method" in sem else 0,
        "mean_transpile_runtime_s": float(pd.to_numeric(
            log.get("transpile_runtime"), errors="coerce").mean()),
        "basis": BASIS,
    }
    # Four questions, answered separately (never merged into one verdict).
    c0 = groups[groups.variant == "C0"].groupby("model").mdale.mean()
    c1 = groups[groups.variant == "C1"].groupby("model").mdale.mean()
    d0 = drift[drift.variant == "C0"].ks_stat.max() if len(drift) else float("nan")
    d1 = drift[drift.variant == "C1"].ks_stat.max() if len(drift) else float("nan")
    summary["questions"] = {
        "q1_representation_shift_correlates_with_error": "reported via feature_drift.csv + C0 baseline",
        "q2_canonicalisation_reduces_drift": {"C0_max_KS": d0, "C1_max_KS": d1,
                                              "reduced": bool(d1 < d0)},
        "q3_canonicalisation_improves_prediction": {
            "C0_mean_mdale": float(c0.mean()) if len(c0) else None,
            "C1_mean_mdale": float(c1.mean()) if len(c1) else None,
            "improved": bool(len(c0) and len(c1) and c1.mean() < c0.mean())},
        "q4_cost_worth_it": {"mean_transpile_runtime_s": summary["mean_transpile_runtime_s"],
                             "note": "compare with EXP-04 feature-extraction cost"},
    }
    ex.save_metrics(**summary)
    ex.finalize()
    print("\n=== C0-C3 CROSS-SOURCE MdALE ===")
    if len(groups):
        print(groups.pivot_table(index="model", columns="variant",
                                 values="mdale").round(4).to_string())
        print("\n=== MdAPE (%) ===")
        print(groups.pivot_table(index="model", columns="variant",
                                 values="mdape_pct").round(2).to_string())
    print("\n=== SUMMARY ===")
    import json
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
