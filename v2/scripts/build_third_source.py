#!/usr/bin/env python
"""Build the QASMBench third-source tables for EXP-15.

This script deliberately writes **only** into
``processed_data/third_source_qasmbench/``. The frozen V1 tables in
``processed_data/`` (circuit_features / logical_resources /
fault_tolerant_resources) are never read-modified: every EXP-01..EXP-14
number and the paper text keep tracing to those frozen tables.

Pipeline for each QASMBench file that passes the static filter:

1. parse with ``qiskit.qasm2`` after inserting the extended-qelib preamble
   (sx / swap / cswap / cry / rzz), exactly as in the transpile probe;
2. ``circuit_features`` -> raw22 (+ the six post-decomposition descriptors
   once the Clifford+T decomposition has run);
3. ``clifford_t_decompose`` -> T-count / T-depth labels at the pipeline
   epsilon grid (1e-3, 1e-6, 1e-9);
4. ``qec_resources.build`` -> the same FTRE configuration grid (p, budget)
   as the frozen tables, so third-source rows carry log_p / log_budget
   identically to MQT and QCB rows.

Usage:
  python v2/scripts/build_third_source.py \
      --qasm-dir raw_data/QASMBench/probe_20261125 \
      --outdir processed_data/third_source_qasmbench [--timeout 120]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.build_dataset import (AngleSynthesizer, circuit_features,  # noqa: E402
                                  clifford_t_decompose, time_limit)
from scripts.qec_resources import build as build_ftre  # noqa: E402

PREAMBLE = """
gate sx q { u3(pi/2,-pi/2,pi/2) q; }
gate swap a,b { cx a,b; cx b,a; cx a,b; }
gate cswap a,b,c { cx c,b; ccx a,b,c; cx c,b; }
gate cry(theta) a,b { ry(theta/2) b; cx a,b; ry(-theta/2) b; cx a,b; }
gate rzz(theta) a,b { cx a,b; rz(theta) b; cx a,b; }
"""


def family_of(path: str) -> str:
    name = os.path.basename(path).replace(".qasm", "")
    stem = name.split("__")[-1]
    stem = re.split(r"_n?\d", stem)[0]
    return stem or name


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qasm-dir", default="raw_data/QASMBench/probe_20261125")
    ap.add_argument("--outdir", default="processed_data/third_source_qasmbench")
    ap.add_argument("--eps", nargs="+", type=float, default=[1e-3, 1e-6, 1e-9])
    ap.add_argument("--max-qubits", type=int, default=60)
    ap.add_argument("--timeout", type=int, default=120)
    args = ap.parse_args()

    from qiskit import qasm2

    qasm_dir = ROOT / args.qasm_dir
    outdir = ROOT / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / "processed_data" / "qec_model_config.json").read_text())

    files = sorted(glob.glob(str(qasm_dir / "**" / "*.qasm"), recursive=True))
    synth = AngleSynthesizer()

    feat_rows, lab_rows, skipped, t_start = [], [], [], time.time()
    for f in files:
        rel = os.path.relpath(f, qasm_dir)
        text = open(f, encoding="utf-8", errors="ignore").read()
        # static filter: classical feed-forward (`if(c==...)`) cannot be
        # transpiled to a fixed Clifford+T sequence and is excluded.
        if re.search(r"\bif\s*\(", text):
            skipped.append({"file": rel, "reason": "conditional_feedforward"})
            continue
        inc = 'include "qelib1.inc";'
        body = text.replace(inc, inc + "\n" + PREAMBLE, 1) if inc in text else PREAMBLE + "\n" + text
        t0 = time.time()
        try:
            with time_limit(args.timeout):
                qc = qasm2.loads(body)
                n = qc.num_qubits
                if n > args.max_qubits:
                    skipped.append({"file": rel, "reason": f"qubits={n}>{args.max_qubits}"})
                    continue
                cid = f"qasmb-{rel.replace(os.sep, '/').replace('.qasm', '')}"
                feats = circuit_features(qc)
                structural, labels = clifford_t_decompose(qc, args.eps, synth)
        except Exception as exc:  # noqa: BLE001 - timeout / parse / transpile failures
            skipped.append({"file": rel, "reason": f"{type(exc).__name__}: {str(exc)[:160]}",
                            "seconds": round(time.time() - t0, 1)})
            continue

        feats.update(structural)
        feats.update({"circuit_id": cid, "source": "QASMBench",
                      "algorithm": family_of(f), "abstraction_level": "INDEP",
                      "requested_size": int(feats["num_qubits"]),
                      "qasm_sha256": sha256_text(text), "qasm_file": rel,
                      "seconds": round(time.time() - t0, 1)})
        feat_rows.append(feats)
        for eps, lab in labels.items():
            lab_rows.append({
                "circuit_id": cid, "algorithm": family_of(f), "source": "QASMBench",
                "abstraction_level": "INDEP", "num_qubits": feats["num_qubits"],
                "synthesis_epsilon": eps, "logical_t_count": lab["t_count"],
                "logical_t_depth": lab["t_depth_serial"], "t_depth_structural":
                lab["t_depth_serial"], "t_per_rotation": lab["t_per_rotation"],
                "logical_qubits": feats["num_qubits"],
                "clifford_count": structural["clifford_ops_after_ct"],
                "cx_count": structural["cx_after_ct"],
            })
        print(f"labeled {rel} q={n} {feats['seconds']}s", flush=True)

    feats_df = pd.DataFrame(feat_rows)
    labs_df = pd.DataFrame(lab_rows)
    ftre_df = build_ftre(labs_df, feats_df, cfg)

    feats_df.to_parquet(outdir / "circuit_features.parquet", index=False)
    labs_df.to_parquet(outdir / "logical_resources.parquet", index=False)
    ftre_df.to_parquet(outdir / "fault_tolerant_resources.parquet", index=False)

    meta = {
        "source": "QASMBench",
        "qasm_dir": args.qasm_dir,
        "n_files_scanned": len(files),
        "n_labeled": len(feat_rows),
        "n_label_rows": len(labs_df),
        "n_ftre_rows": len(ftre_df),
        "epsilon_grid": args.eps,
        "max_qubits": args.max_qubits,
        "timeout_seconds": args.timeout,
        "n_families": int(feats_df.algorithm.nunique()) if len(feats_df) else 0,
        "qubit_range": ([int(feats_df.num_qubits.min()), int(feats_df.num_qubits.max())]
                        if len(feats_df) else None),
        "depth_median": float(feats_df.circuit_depth.median()) if len(feats_df) else None,
        "n_skipped": len(skipped),
        "skipped": skipped,
        "elapsed_seconds": round(time.time() - t_start, 1),
        "qiskit_version": __import__("qiskit").__version__,
        "grindsynth_available": synth._gridsynth is not None,
        "frozen_tables_untouched": True,
    }
    (outdir / "build_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in meta.items() if k != "skipped"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
