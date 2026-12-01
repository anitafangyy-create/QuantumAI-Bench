"""Build the submission artifact bundle (code + ledger + aggregate results).

Row-level prediction intermediates, venvs, raw/processed corpora and run logs
are excluded; aggregate metrics, ledgers, tables, figures, manuscript sources
and frozen audit manifests are included. Mirrors the proven 20261125 bundle
layout. Usage:

    python v2/scripts/build_artifact_zip.py [--output PATH] [--dry-run]
"""
from __future__ import annotations

import argparse
import fnmatch
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SKIP_DIRS = {
    ".git", ".venv", ".venv-gnn", ".venv-liqtr", ".venv-tket", "venv", "env",
    "raw_data", "processed_data", "logs", "__pycache__", ".pytest_cache",
    ".workbuddy", ".idea", ".vscode", ".ipynb_checkpoints",
}
SKIP_FILES = {".DS_Store"}
SKIP_SUFFIX = {".pyc", ".pyo", ".exp"}
# LaTeX build intermediates (the compiled PDF and .bbl are kept).
SKIP_STEM_SUFFIX = {
    "manuscript.aux", "manuscript.out", "manuscript.log", "manuscript.blg",
    "manuscript.fls", "manuscript.fdb_latexmk",
}
# Heavy per-record / row-level intermediates (regenerable; aggregates kept).
HEAVY_PATTERNS = [
    "*predictions*.csv", "*predictions*.parquet",
    "per_row_errors.csv", "topk_regret_circuit.csv",
    "_rr_part_*.csv", "_rr_circ_*.npz",
]
# v1 legacy evaluation prediction dumps explicitly excluded by gitignore.
V1_EVAL_EXCLUDE = {"per_row_errors.csv", "predictions_*.csv"}


def excluded(rel: Path) -> tuple[bool, str]:
    parts = set(rel.parts)
    if parts & SKIP_DIRS:
        return True, "dir"
    if any(part.startswith(".") for part in rel.parts[:-1]):
        return True, "hidden-dir"
    if rel.parts and rel.parts[0].startswith("manuscript."):
        return True, "legacy-manuscript"
    if rel.parts and rel.parts[0] == "paper":
        return True, "legacy-paper-dir"
    if rel.name in SKIP_FILES or rel.suffix in SKIP_SUFFIX:
        return True, "file"
    if rel.name in SKIP_STEM_SUFFIX:
        return True, "latex-intermediate"
    for pat in HEAVY_PATTERNS:
        if fnmatch.fnmatch(rel.name, pat):
            return True, f"heavy:{pat}"
    if str(rel).startswith("results/evaluation/"):
        for pat in V1_EVAL_EXCLUDE:
            if fnmatch.fnmatch(rel.name, pat):
                return True, f"v1-eval:{pat}"
    return False, ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    included: list[Path] = []
    excluded_log: list[tuple[Path, str]] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT)
        drop, why = excluded(rel)
        if drop:
            excluded_log.append((rel, why))
            continue
        included.append(rel)

    included.sort()
    total = sum((ROOT / p).stat().st_size for p in included)
    print(f"included {len(included)} files, {total/1e6:.1f} MB")
    by_reason: dict[str, int] = {}
    for _, why in excluded_log:
        by_reason[why] = by_reason.get(why, 0) + 1
    for why, n in sorted(by_reason.items()):
        print(f"  excluded {n} ({why})")

    if args.dry_run:
        for p in included:
            print("  +", p)
        return

    out = Path(args.output) if args.output else ROOT.parent / (
        ROOT.name + "-artifact.zip"
    )
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in included:
            z.write(ROOT / p, ROOT.name + "/" + str(p))
    print(f"wrote {out} ({out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
