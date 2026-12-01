"""Quick probe: how expensive is V1-equivalent decomposition on real circuits?

Run BEFORE re-running EXP-04 so its sample size / repeat count can be set
from measured cost rather than guessed. No results are written.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "v2")
from src.common import load_v1, rebase  # noqa: E402
from src.cost_model import (canonical_basis, decompose, load_circuit,  # noqa: E402
                            rotation_angles)

EPS = [1e-3, 1e-6, 1e-9]
MAX_ANGLES = 48


def main():
    feat, lab, ft, man = load_v1()
    mp = man.set_index("circuit_id")
    rng = np.random.default_rng(7)
    f = feat.copy()
    f["bin"] = pd.cut(f.num_qubits, [0, 8, 16, 30, 100],
                      labels=["small", "medium", "large", "xlarge"])
    picks = []
    for src in sorted(f.source.unique()):
        g = f[f.source == src]
        for b in ["small", "medium", "large", "xlarge"]:
            sub = g[g["bin"] == b]
            if len(sub):
                picks.append(sub.iloc[0])
    picks = picks[:12]
    print(f"probe circuits: {len(picks)}", flush=True)
    recs = []
    for row in picks:
        cid = row.circuit_id
        if cid not in mp.index:
            continue
        r = mp.loc[cid]
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]
        p = rebase(r.qasm_path)
        if p is None or not p.exists():
            continue
        t0 = time.perf_counter()
        try:
            qc = load_circuit(p)
        except Exception as exc:
            print("parse fail", cid, exc, flush=True)
            continue
        t1 = time.perf_counter()
        base = canonical_basis(qc)
        t2 = time.perf_counter()
        angles, n_non, n_cliff, trunc = rotation_angles(base, MAX_ANGLES)
        t3 = time.perf_counter()
        dec = decompose(base, EPS, {}, MAX_ANGLES)
        t4 = time.perf_counter()
        recs.append({"source": str(row.source), "qubits": int(row.num_qubits),
                     "parse": t1 - t0, "transpile": t2 - t1,
                     "angle_enum": t3 - t2, "decompose": t4 - t3,
                     "n_nonclifford_rz": n_non, "n_clifford_rz": n_cliff,
                     "n_unique_used": len(angles), "n_truncated": trunc,
                     "t_count": dec[EPS[0]]["t_count"]})
        print(f"  {str(row.source)[:12]:12s} q={int(row.num_qubits):3d} "
              f"rz_noncliff={n_non:6d} used={len(angles):3d} trunc={trunc:5d} "
              f"transpile={t2-t1:.3f}s decompose={t4-t3:.3f}s", flush=True)
    d = pd.DataFrame(recs)
    if len(d):
        print("\n=== medians ===")
        print(d[["parse", "transpile", "angle_enum", "decompose",
                 "n_nonclifford_rz", "n_unique_used", "n_truncated"]].median().round(4).to_string())
        est = d.decompose.sum() * 5 * (300 / max(len(d), 1))
        print(f"\nrough EXP-04 decompose-only estimate for 300 circuits x 5 repeats: {est:.0f}s "
              f"({est/60:.1f} min)")


if __name__ == "__main__":
    main()
