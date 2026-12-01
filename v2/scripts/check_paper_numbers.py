#!/usr/bin/env python3
"""Traceability check: paper ledger numbers vs frozen experiment outputs.

Reads ``paper/main_results.yaml`` and the frozen EXP-01 headline table, then
verifies:

  * the cross-source RF/HGB MdAPE in the ledger match the frozen CSV;
  * every result directory named in ``_sources`` carries an
    ``input_manifest.json`` and ``metrics.json``;
  * no ledger headline scalar is null where an experiment source is recorded.

Exit code is nonzero on any mismatch. Expected values are read from the YAML
ledger, not hard-coded here.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "v2"
V2RES = V2 / "results"
YAML = V2 / "paper" / "main_results.yaml"
EXP01 = V2RES / "EXP01_metric_audit_v2_20261110"


def main() -> int:
    problems: list[str] = []

    if not YAML.exists():
        print(f"FAIL: ledger missing: {YAML}")
        return 1
    results = yaml.safe_load(YAML.read_text())

    # Headline cross-source MdAPE must trace to the frozen EXP-01 CSV.
    mt_path = EXP01 / "metrics_by_protocol.csv"
    if mt_path.exists():
        mt = pd.read_csv(mt_path)
        cs = mt[(mt.protocol == "crosssrc") & (mt.target == "logical_t_count")]
        ledger = results.get("cross_source", {})
        for model, key in [("rf", "random_forest_mdape_pct"),
                           ("hgb", "gradient_boosting_mdape_pct")]:
            row = cs[cs.model == model]
            if len(row) == 0 or key not in ledger or ledger[key] is None:
                problems.append(f"missing headline for {model}")
                continue
            csv_val = float(row.iloc[0].mdape_pct)
            if abs(csv_val - float(ledger[key])) > 1e-6:
                problems.append(f"{key}: ledger={ledger[key]} csv={csv_val}")
    else:
        problems.append(f"frozen EXP-01 table missing: {mt_path}")

    # Every recorded source directory must carry manifest and metrics.
    sources = results.get("_sources", {})
    for label, dirname in sources.items():
        if dirname is None:
            continue
        d = V2RES / dirname
        if not d.exists():
            problems.append(f"source dir missing for {label}: {dirname}")
            continue
        if not (d / "input_manifest.json").exists():
            problems.append(f"{dirname}: input_manifest.json missing")
        if not (d / "metrics.json").exists():
            problems.append(f"{dirname}: metrics.json missing")

    # Null headline scalars under a recorded experiment source are gaps.
    for section, vals in results.items():
        if section.startswith("_") or not isinstance(vals, dict):
            continue
        for k, v in vals.items():
            if v is None and k in sources:
                problems.append(f"{section}.{k} is null but source {k} recorded")

    if problems:
        print("FAIL:")
        for p in problems:
            print("  -", p)
        return 1
    print("PASS: paper numbers trace to frozen outputs; manifests present.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
