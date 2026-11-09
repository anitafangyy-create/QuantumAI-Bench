"""P1: repeated training subsets for protocols B, C and D.

Protocols B-D are reported from deterministic splits, i.e. one run per configuration. This script
resamples the *training* side five times (80% of training circuits, drawn without replacement at
circuit level, test side untouched) and reports the subset-to-subset spread together with a
circuit-clustered bootstrap interval. It does not change the reported headline numbers; it turns
"single run" into "five independent training subsets" for the three transfer protocols.

The work is split into shards so that several ordinary OS processes can run in parallel; a
multiprocessing pool is deliberately not used (forking after pyarrow starts its thread pools
deadlocks in this environment).

  python scripts/p1_repeated_runs.py --shard 0 --shards 6
  ...
  python scripts/p1_repeated_runs.py --merge

Outputs
  results/evaluation/repeated_runs.csv           per (protocol, target, model, rep) metrics
  results/evaluation/repeated_runs_summary.json  mean/SD/range over reps + pooled circuit bootstrap CI
"""

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_models as tm  # noqa: E402

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "results" / "evaluation"
TARGETS = ("logical_t_count", "physical_qubits")
MODELS = ("rf", "xgb")
PROTOCOLS = ("loso", "scale", "crosssrc")
SEEDS = (11, 12, 13, 14, 15)
THRESHOLD = 16

_DF = None
_SRC = None
FRAC = 0.8
_CACHE = {}


def _init(frac: float):
    global _DF, _SRC, FRAC
    _DF = tm.load_data()
    FRAC = frac
    _SRC = "source" if "source" in _DF.columns else "source_feat"
    # dropna copies the whole frame; doing it per task dominated the run time, so cache it per target
    keep = ["circuit_id", "algorithm", "num_qubits", _SRC, *TARGETS] \
        + [c for c in tm.STRUCT_FEATURES + tm.CONFIG_FEATURES if c in _DF.columns]
    keep = [c for c in dict.fromkeys(keep) if c in _DF.columns]
    slim = _DF[keep].copy()
    _DF = None
    for tgt in TARGETS:
        _CACHE[tgt] = slim[slim[tgt].notna()]
    del slim


def _make(name: str):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    cols = _CACHE[TARGETS[0]].columns if _CACHE else _DF.columns
    numeric = [c for c in tm.STRUCT_FEATURES + tm.CONFIG_FEATURES if c in cols]
    pre = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                                              ("sc", StandardScaler())]), numeric)], remainder="drop")
    if name == "rf":
        est = RandomForestRegressor(n_estimators=120, min_samples_leaf=2,
                                        n_jobs=int(os.environ.get("RR_JOBS", "-1")), random_state=0)
    else:
        est = HistGradientBoostingRegressor(max_iter=400, max_depth=6, learning_rate=0.08,
                                            l2_regularization=1.0, random_state=0)
    return Pipeline([("pre", pre), ("est", est)]), numeric


def _subset(ids, seed: int, frac: float):
    rng = np.random.default_rng(seed)
    ids = np.asarray(ids)
    k = max(int(len(ids) * frac), 1)
    return set(rng.choice(ids, size=k, replace=False).tolist())


def _task(protocol: str, target: str, model: str, rep: int, fold):
    df = _CACHE[target]
    seed = SEEDS[rep]

    if protocol == "crosssrc":
        tr_all = df[df[_SRC] != tm.EXTERNAL_SOURCE]
        keep = _subset(tr_all["circuit_id"].unique(), seed, FRAC)
        tr = tr_all[tr_all.circuit_id.isin(keep)]
        te = df[df[_SRC] == tm.EXTERNAL_SOURCE]
    elif protocol == "scale":
        tr_all = df[df.num_qubits <= THRESHOLD]
        keep = _subset(tr_all["circuit_id"].unique(), seed, FRAC)
        tr = tr_all[tr_all.circuit_id.isin(keep)]
        te = df[df.num_qubits > THRESHOLD]
    else:
        if fold is None:
            return None
        tr_all = df[df.algorithm != fold]
        keep = _subset(tr_all["circuit_id"].unique(), seed, FRAC)
        tr = tr_all[tr_all.circuit_id.isin(keep)]
        te = df[df.algorithm == fold]

    if len(tr) < 50 or len(te) < 20:
        return None
    pipe, numeric = _make(model)
    pipe.fit(tr[numeric], np.log1p(tr[target]))
    pred = pipe.predict(te[numeric])
    return te[target].to_numpy(float), np.asarray(pred, float), te["circuit_id"].to_numpy()


def _mdape(y_true: np.ndarray, y_pred_log: np.ndarray):
    from sklearn.metrics import r2_score
    y_pred_log = np.clip(y_pred_log, -50.0, 20.0)
    y_pred = np.clip(np.expm1(y_pred_log), 0, None)
    pos = y_true > 0
    r = np.abs(np.log10(np.maximum(y_pred[pos] / y_true[pos], 1e-300))
               if pos.any() else np.array([0.0]))
    md = float(np.median(np.minimum(r * 100, 1e6))) if pos.any() else float("nan")
    f10 = float(np.mean(r > 1.0)) if pos.any() else float("nan")
    r2 = float(r2_score(np.log1p(y_true), y_pred_log))
    return md, f10, r2


def _circuit_medians(y, p, cid):
    pred = np.clip(np.expm1(np.clip(p, -50.0, 20.0)), 0, None)
    lg = np.abs(np.log10(np.maximum(pred / np.maximum(y, 1e-300), 1e-300)))
    return pd.Series(lg).groupby(cid).median().to_numpy()


def build_tasks(reps, folds):
    tasks = []
    for protocol in PROTOCOLS:
        for target in TARGETS:
            for model in MODELS:
                for rep in range(reps):
                    if protocol == "loso":
                        for fold in folds:
                            tasks.append((protocol, target, model, rep, fold))
                    else:
                        tasks.append((protocol, target, model, rep, None))
    return tasks


def loso_folds(df):
    src = "source" if "source" in df.columns else "source_feat"
    sub = df.dropna(subset=["logical_t_count"])
    sub = sub[sub[src] != tm.EXTERNAL_SOURCE]
    folds = []
    for algo in sorted(sub["algorithm"].dropna().unique()):
        if (len(sub[sub["algorithm"] == algo]) >= 20
                and sub[sub["algorithm"] != algo]["circuit_id"].nunique() >= 10):
            folds.append(algo)
    return folds


def bootstrap_median_factor(x, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(x)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        stats[b] = np.median(x[rng.integers(0, n, n)])
    return (float(10 ** np.median(x)), float(10 ** np.percentile(stats, 2.5)),
            float(10 ** np.percentile(stats, 97.5)))


def _dump(shard, rows, circ):
    recs = []
    for key, chunks in rows.items():
        proto, target, model, rep = key.split("|")
        y = np.concatenate([c[0] for c in chunks])
        p = np.concatenate([c[1] for c in chunks])
        md, f10, r2 = _mdape(y, p)
        recs.append({"protocol": proto, "target": target, "model": model, "rep": int(rep),
                     "n_test": int(len(y)), "n_folds": len(chunks), "mdape_pct": round(md, 4),
                     "frac_gt_10x": round(f10, 4), "r2_log": round(r2, 4)})
    pd.DataFrame(recs).to_csv(EVAL / f"_rr_part_{shard}.csv", index=False)
    np.savez_compressed(EVAL / f"_rr_circ_{shard}.npz",
                        **{k: np.concatenate(v) for k, v in circ.items()})
    return recs


def run_shard(shard: int, shards: int, reps: int, frac: float):
    _init(frac)
    folds = loso_folds(_CACHE["logical_t_count"])
    tasks = build_tasks(reps, folds)
    # Shard by (protocol, target, model, rep) so an entire repetition lands on one
    # worker: MdAPE is a median over rows and cannot be averaged across partial folds.
    units = {}
    for t in tasks:
        units.setdefault(t[:4], []).append(t)
    load = [0] * shards
    mine = []
    for key in units:  # greedy balance; LOSO units hold 32 folds, the others hold 1
        j = min(range(shards), key=lambda i: (load[i], i))
        load[j] += len(units[key])
        if j == shard:
            mine.extend(units[key])
    print(f"shard {shard}/{shards}: {len(mine)} of {len(tasks)} tasks, {len(folds)} folds", flush=True)

    rows, circ = {}, {}
    for k, t in enumerate(mine, start=1):
        out = _task(*t)
        if out is not None:
            y, p, cid = out
            key = f"{t[0]}|{t[1]}|{t[2]}|{t[3]}"
            rows.setdefault(key, []).append((y, p))
            circ.setdefault(key, []).append(_circuit_medians(y, p, cid))
        if k % 10 == 0:
            print(f"  {k}/{len(mine)}", flush=True)
        if k % 25 == 0:  # checkpoint: a partial shard is still usable after an interruption
            _dump(shard, rows, circ)
            print(f"  checkpoint at {k}/{len(mine)}", flush=True)

    recs = []
    for key, chunks in rows.items():
        proto, target, model, rep = key.split("|")
        y = np.concatenate([c[0] for c in chunks])
        p = np.concatenate([c[1] for c in chunks])
        md, f10, r2 = _mdape(y, p)
        recs.append({"protocol": proto, "target": target, "model": model, "rep": int(rep),
                     "n_test": int(len(y)), "n_folds": len(chunks), "mdape_pct": round(md, 4),
                     "frac_gt_10x": round(f10, 4), "r2_log": round(r2, 4)})
    recs = _dump(shard, rows, circ)
    print(f"shard {shard} done: {len(recs)} rows", flush=True)


def merge(reps: int, frac: float):
    rr = pd.concat([pd.read_csv(p) for p in sorted(EVAL.glob("_rr_part_*.csv"))], ignore_index=True)
    rr = rr.sort_values(["protocol", "target", "model", "rep"]).reset_index(drop=True)
    rr.to_csv(EVAL / "repeated_runs.csv", index=False)

    circ = {}
    for p in sorted(EVAL.glob("_rr_circ_*.npz")):
        with np.load(p) as z:
            for k in z.files:
                circ.setdefault(k, []).append(z[k])

    agg = {}
    for k, g in rr.groupby(["protocol", "target", "model"]):
        key = "|".join(k)
        if len(g) < reps or g.n_folds.min() < 1:
            print(f"SKIP {key}: only {len(g)} of {reps} repetitions present", flush=True)
            continue
        pooled = np.concatenate([np.concatenate(circ[f"{key}|{int(r)}"]) for r in g.rep])
        factor, lo, hi = bootstrap_median_factor(pooled)
        agg[key] = {
            "mdape_mean": round(float(g.mdape_pct.mean()), 4),
            "mdape_sd": round(float(g.mdape_pct.std(ddof=1)), 4),
            "mdape_min": round(float(g.mdape_pct.min()), 4),
            "mdape_max": round(float(g.mdape_pct.max()), 4),
            "frac_gt_10x_mean": round(float(g.frac_gt_10x.mean()), 4),
            "frac_gt_10x_sd": round(float(g.frac_gt_10x.std(ddof=1)), 4),
            "median_factor": round(factor, 4),
            "median_factor_ci95": [round(lo, 4), round(hi, 4)],
            "n_reps": int(len(g)),
            "n_test_rows_per_rep": int(g.n_test.iloc[0]),
        }
        print(f"{key}: {agg[key]['mdape_mean']:.2f} +/- {agg[key]['mdape_sd']:.2f}  "
              f"factor {factor:.2f} [{lo:.2f}, {hi:.2f}]", flush=True)

    (EVAL / "repeated_runs_summary.json").write_text(json.dumps({
        "design": {"protocols": list(PROTOCOLS), "repetitions": reps,
                   "training_subset_fraction": frac,
                   "sampling": "circuit-level without replacement, test side fixed",
                   "seeds": list(SEEDS[:reps]),
                   "bootstrap": "2,000 circuit-clustered resamples of pooled per-circuit median errors",
                   "note": "B-D only; Protocol A is covered by seed_variance.csv"},
        "results": agg}, indent=2))
    print("written: repeated_runs.csv, repeated_runs_summary.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--frac", type=float, default=0.8)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.merge:
        merge(args.reps, args.frac)
    else:
        run_shard(args.shard, args.shards, args.reps, args.frac)


if __name__ == "__main__":
    main()
