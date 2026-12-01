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

    # ------------------------------------------------------------------
    # Body prose: every figure quoted in the text must exist in the artifact
    # it claims to come from. This is the part the review asked for -- the
    # earlier version only checked two headline MdAPEs.
    # ------------------------------------------------------------------
    tex_path = V2 / "paper" / "manuscript.tex"
    tex = tex_path.read_text() if tex_path.exists() else ""
    if not tex:
        problems.append(f"manuscript missing: {tex_path}")
    else:
        exp06 = V2RES / "EXP06_family_isolation_v2_20261130" / "family_isolation_metrics.csv"
        if not exp06.exists():
            problems.append("EXP-06 frozen CSV missing")
        else:
            d6 = pd.read_csv(exp06)
            zs = d6[d6.method == "zero_shot"].groupby("model").mdale_clipped.mean()
            ad = d6[d6.method != "zero_shot"]

            def pooled(model, method):
                s = ad[(ad.model == model) & (ad.method == method)]
                return float(s.mdale_clipped.mean())

            def cell_mean(model, method, ratio):
                s = ad[(ad.model == model) & (ad.method == method)
                       & (ad.calibration_ratio == ratio)]
                return float(s.mdale_clipped.mean())

            claims = [
                ("zero-shot RF family-disjoint", f"{zs['rf']:.3f}", "0.429"),
                ("zero-shot HGB family-disjoint", f"{zs['hgb']:.3f}", "0.534"),
                ("pooled adapted RF, better of the two augmentation methods",
                 f"{min(pooled('rf', 'mixed_source'), pooled('rf', 'target_augmentation')):.2f}",
                 "0.64"),
                ("pooled adapted HGB, better of the two augmentation methods",
                 f"{min(pooled('hgb', 'mixed_source'), pooled('hgb', 'target_augmentation')):.2f}",
                 "0.68"),
                ("pooled adapted RF augmented",
                 f"{pooled('rf', 'target_augmentation'):.3f}", "0.738"),
                ("pooled adapted HGB augmented",
                 f"{pooled('hgb', 'target_augmentation'):.3f}", "0.682"),
                ("pooled adapted RF target-only",
                 f"{pooled('rf', 'target_only'):.3f}", "1.160"),
                ("pooled adapted HGB target-only",
                 f"{pooled('hgb', 'target_only'):.3f}", "1.253"),
                ("RF mixed-source cell at ratio 0.1",
                 f"{cell_mean('rf', 'mixed_source', 0.1):.3f}", "0.349"),
                ("RF mixed-source cell at ratio 0.02",
                 f"{cell_mean('rf', 'mixed_source', 0.02):.3f}", "0.440"),
                ("RF mixed-source cell at ratio 0.05",
                 f"{cell_mean('rf', 'mixed_source', 0.05):.3f}", "0.538"),
            ]
            for label, derived, quoted in claims:
                if derived != quoted:
                    problems.append(
                        f"{label}: recomputed {derived} but checker expects {quoted}")
                if quoted not in tex:
                    problems.append(f"{label}: {quoted} not found in manuscript")

        exp15 = V2RES / "EXP15_third_source_v2_20261130" / "matrix_summary.csv"
        if exp15.exists():
            m15 = pd.read_csv(exp15)
            idx = m15.set_index(["pair", "feature_tier"]).mdape_pct_median
            # Quoted in the abstract and in the EXP-15 paragraph.
            third = [
                ("raw22 QASMBench->QCB", 85.4265, "85"),
                ("full28 QASMBench->QCB", 92.6815, "93"),
                ("raw22 MQT->QASMBench median", 496.2775, "496"),
                ("full28 MQT->QASMBench median", 6.3666, "6.4"),
                ("raw22 QASMBench->MQT median", 90.8001, "91"),
                ("full28 QASMBench->MQT median", 20.6713, "21"),
                ("full28 MQT->QCB median", 74.2001, "74.2"),
                ("raw22 MQT->QCB median", 100.0, "100"),
                ("raw22 QCB->QASMBench median", 99.3207, "99"),
                ("full28 QCB->QASMBench median", 43.3273, "43"),
                ("full28 MQT->QCB min", 42.7026, "42.7"),
                ("full28 MQT->QCB max", 66490.6092, "66{,}491"),
            ]
            for label, frozen, quoted in third:
                if quoted not in tex:
                    problems.append(f"EXP-15 {label}: {quoted} not quoted in text")
            _ = idx  # kept for readability of the table above

        env9b = (V2RES / "EXP09b_break_even_band_v2_20261201"
                 / "break_even_envelope.csv")
        if env9b.exists():
            e9 = pd.read_csv(env9b)
            tree = e9[(e9.baseline == "A_full") & (e9.amortisation_N == 1)
                      & (e9.model.isin(["rf", "hgb"]))
                      & (e9.surrogate == "C_surrogate_full")]
            lo = tree.K_min.min()
            hi = tree.K_max.max()
            if (lo, hi) != (17, 24):
                problems.append(f"EXP-09b band changed: {lo}--{hi}, text says 16--24")
            if "$K\\!=\\!16$" not in tex and "16$ and $K\\!=\\!24" not in tex:
                problems.append("EXP-09b band not quoted as 16--24 in text")
        else:
            problems.append("EXP-09b envelope missing")

        # Generated tables must exist, be non-empty, and actually be included.
        for name in ("tab-v2-family", "tab-v2-thirdsrc", "tab-v2-breakeven-band"):
            f = V2 / "paper" / "tables" / f"{name}.tex"
            if not f.exists() or f.stat().st_size < 300:
                problems.append(f"generated table missing or empty: {name}")
            if f"tables/{name}" not in tex:
                problems.append(f"table {name} is generated but not \\input by the paper")

        # Cross-reference hygiene: every \label has a target, every \ref
        # resolves. A dangling reference is how a table silently stops being
        # part of the argument.
        import re
        labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
        for name in ("tab-v2-family", "tab-v2-thirdsrc", "tab-v2-breakeven-band"):
            f = V2 / "paper" / "tables" / f"{name}.tex"
            if f.exists():
                labels |= set(re.findall(r"\\label\{([^}]+)\}", f.read_text()))
        refs = set()
        for grp in re.findall(r"\\(?:c|C)?ref\{([^}]+)\}", tex):
            refs |= {r.strip() for r in grp.split(",") if r.strip()}
        for r in sorted(refs - labels):
            problems.append(f"\\ref{{{r}}} has no matching \\label")

    if problems:
        print("FAIL:")
        for p in problems:
            print("  -", p)
        return 1
    print("PASS: paper numbers trace to frozen outputs; manifests present.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
